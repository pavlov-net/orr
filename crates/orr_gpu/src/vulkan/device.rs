//! Device creation and the state every object shares.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::{CStr, CString, c_char};
use std::mem::{DropGuard, ManuallyDrop};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use std::time::Duration;

use lye::vk;
use lye::vk::TaggedStructure as _;

use super::coopmat;
use super::coopvec::component;
use super::debug::{MessageCount, messenger_info, name_object};
use super::diagnostics::{Breadcrumbs, Diagnostics, FaultFns, Trail};
use super::features::{self, SURFACE_INSTANCE_EXTENSIONS, SURFACE_MAINTENANCE, Selection, has};
use super::garbage::{Garbage, Item, MAX_TIMELINES};
use super::heap::Heaps;
use super::host_memory;
use super::interop::ClassicBind;
use super::memory::{MemoryTypes, Pools, Range, buffer_info, buffer_usage};
#[cfg(feature = "nsight-perf")]
use super::perf::{self, Perf};
use super::portable;
use super::queue::{Calibration, Queue, Timeline, timeline_semaphore};
use super::reclaim::{Reclaimer, Reclaiming};
use super::rtas::{NativeClusters, cluster_caps};
use super::surface;
use super::texture::{image_info, vk_format};
use crate::accel::{EmptyTlas, build_empty_tlas};
use crate::clusters::{self, Clusters};
use crate::compile::Creations;
use crate::steps::Issued;
use crate::{
    Caps, CooperativeVectorCombination, DebugInfo, DeviceDesc, DiagnosticsReport, Error, Format,
    Limits, MemoryKind, PassResult, QueueKind, QueueRequest, TextureDesc, TextureUsage,
    TimelinePoint, Tlas, Validation, Variant,
};
use orr_memory::AllocatorDesc;

/// State every object of one device shares. Objects hold it through an `Arc`, so it is
/// destroyed after the last of them.
pub(crate) struct Shared {
    pub(super) entry: lye::Entry,
    pub(super) instance: lye::Instance,
    pub(super) physical: vk::PhysicalDevice,
    pub(super) device: lye::Device,
    pub(super) heap_fn: lye::ext::descriptor_heap::Device,
    pub(super) accel_fn: lye::khr::acceleration_structure::Device,
    /// With cluster and partitioned acceleration structures of its own.
    pub(crate) native_clusters: Option<NativeClusters>,
    /// What stands in for them, and their debug check, while the [`Device`] is held.
    pub(crate) clusters: OnceLock<Weak<Clusters>>,
    /// With `Caps::device_address_commands`.
    pub(super) dac_fn: Option<lye::khr::device_address_commands::Device>,
    /// With `Caps::indirect_copy`.
    pub(super) indirect_copy_fn: Option<lye::khr::copy_memory_indirect::Device>,
    /// With `Caps::memory_decompression`.
    pub(super) decompress_fn: Option<lye::ext::memory_decompression::Device>,
    /// With cooperative vectors (`Caps::cooperative_vector` not empty).
    pub(super) coop_fn: Option<lye::nv::cooperative_vector::Device>,
    /// With `Caps::occupancy_priority`.
    pub(super) occupancy_fn: Option<lye::nv::compute_occupancy_priority::Device>,
    /// With `Caps::generated_commands`.
    pub(super) generated_fn: Option<lye::ext::device_generated_commands::Device>,
    /// With `Caps::host_memory_import`.
    pub(super) host_memory_fn: Option<lye::ext::external_memory_host::Device>,
    /// The driver is lavapipe, whose code loads need [`super::spirv::guard_loads`].
    pub(super) reads_untaken: bool,
    /// `nonCoherentAtomSize`.
    pub(super) non_coherent_atom: u64,
    /// `maxMemoryAllocationSize`.
    pub(super) max_allocation: u64,
    /// `maxBufferSize`.
    pub(super) max_buffer: u64,
    pub(super) mesh_fn: lye::ext::mesh_shader::Device,
    /// Pass statistics count task and mesh shader invocations.
    pub(super) mesh_queries: bool,
    pub(super) rt_fn: Option<lye::khr::ray_tracing_pipeline::Device>,
    pub(super) deferred_fn: lye::khr::deferred_host_operations::Device,
    pub(super) debug_fn: lye::ext::debug_utils::Device,
    pub(super) calibrated_fn: Option<lye::khr::calibrated_timestamps::Device>,
    pub(super) exec_fn: Option<lye::khr::pipeline_executable_properties::Device>,
    /// On devices with the Present queue.
    pub(super) present_fn: Option<PresentFns>,
    messenger: (lye::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT),
    messages: Box<MessageCount>,
    pub(crate) caps: Caps,
    pub(super) creations: Creations,
    /// On a CPU device, every pipeline made, by what it was made of, until the device goes:
    /// lavapipe's cache holds machine code alone, so it takes nearly as long to make a pipeline
    /// again. Destroying one leaves it here.
    pub(super) held: Option<Mutex<HashMap<blake3::Hash, vk::Pipeline>>>,
    /// The file of `DeviceDesc::compile_records`, opened to append.
    pub(super) compile_records: Option<std::fs::File>,
    /// The keys of the pipelines from a cache the file has a record of: a pipeline created
    /// again has the same figures, so it is recorded once.
    pub(super) recorded_hits: Mutex<HashSet<blake3::Hash>>,
    pub(super) heap_props: vk::PhysicalDeviceDescriptorHeapPropertiesEXT<'static>,
    pub(super) as_scratch_align: u32,
    pub(super) memory: MemoryTypes,
    /// The allocator and its pools; dropped in `Drop` before the device.
    pub(super) pools: ManuallyDrop<Pools>,
    /// Distinct queue families of the created queues; buffers and images share across them.
    pub(super) families: Vec<u32>,
    pub(super) timelines: [Option<Timeline>; MAX_TIMELINES],
    /// The semaphores of [`HostTimeline`]s, whose points' timelines count on from
    /// `MAX_TIMELINES`. Destroyed with the device.
    ///
    /// [`HostTimeline`]: super::HostTimeline
    pub(super) host_timelines: Mutex<Vec<vk::Semaphore>>,
    heaps: OnceLock<Heaps>,
    /// `gpu_malloc` and sparse buffers by start address.
    pub(super) buffers: RwLock<BTreeMap<u64, Range>>,
    /// The most recently freed ranges, oldest first.
    pub(super) freed: Mutex<VecDeque<(u64, Range)>>,
    /// Live allocator memory by label and kind.
    pub(super) ledger: crate::memory::Ledger,
    /// Usage of every `gpu_malloc` buffer.
    pub(super) buffer_usage: vk::BufferUsageFlags2,
    pub(super) garbage: Garbage,
    /// Per heap, the bytes of device memory of their own that what waits there has yet to give back.
    pub(super) freeing: [AtomicU64; vk::MAX_MEMORY_HEAPS as usize],
    /// Held while due objects are destroyed, so that an allocation that needs their memory comes
    /// after them.
    pub(super) collecting: Mutex<()>,
    /// How many times some were destroyed.
    pub(crate) collected: AtomicU64,
    pub(super) reclaimer: Reclaimer,
    /// Command lists that frees made while they are open wait for.
    pub(super) lists: Mutex<crate::queue::OpenLists>,
    /// Held while a queue takes sparse binds.
    pub(super) sparse_binding: Mutex<()>,
    pub(super) results: Mutex<VecDeque<(TimelinePoint, Vec<PassResult>)>>,
    /// With `Caps::perf_counters`.
    #[cfg(feature = "nsight-perf")]
    pub(super) perf: Option<Perf>,
    pub(super) calibration: Mutex<Option<Calibration>>,
    pub(super) gpu_zones: crate::profile::GpuZones,
    pub(super) checkpoint_fn: Option<lye::nv::device_diagnostic_checkpoints::Device>,
    pub(super) fault_fn: Option<FaultFns>,
    /// With `Caps::breadcrumbs`.
    pub(super) breadcrumbs: OnceLock<Breadcrumbs>,
    pub(super) trail: Mutex<Trail>,
    /// The report made when device loss was first seen.
    pub(super) lost: OnceLock<DiagnosticsReport>,
    /// The raw queue of each created kind.
    pub(super) queue_handles: [Option<vk::Queue>; MAX_TIMELINES],
    /// The family of each created kind's queue.
    pub(super) families_by_kind: [u32; MAX_TIMELINES],
    /// Every enabled device extension.
    pub(super) extensions: Vec<CString>,
    classic_bind: OnceLock<ClassicBind>,
}

/// Surface and swapchain entry points of a device that presents.
pub(super) struct PresentFns {
    pub(super) surface: lye::khr::surface::Instance,
    /// Those of [`surface::EXTENSIONS`] and [`SURFACE_MAINTENANCE`] the instance has.
    pub(super) surface_extensions: Vec<&'static CStr>,
    pub(super) caps2: lye::khr::get_surface_capabilities2::Instance,
    pub(super) swapchain: lye::khr::swapchain::Device,
    pub(super) wait2: Option<lye::khr::present_wait2::Device>,
    pub(super) latency: Option<lye::nv::low_latency2::Device>,
    pub(super) hdr: Option<lye::ext::hdr_metadata::Device>,
    pub(super) timing: Option<lye::ext::present_timing::Device>,
}

impl Shared {
    pub(super) fn classic_bind(&self) -> &ClassicBind {
        self.classic_bind
            .get()
            .expect("the classic bind exists once the device is created")
    }

    pub(super) fn heaps(&self) -> &Heaps {
        self.heaps
            .get()
            .expect("heaps exist once the device is created")
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: nothing else uses the device any more; every handle below belongs to it
        // and is destroyed once.
        unsafe {
            let _ = self.device.device_wait_idle();
            #[cfg(feature = "nsight-perf")]
            if let Some(p) = self.perf.take() {
                p.shut_down();
            }
            for (_, (_, item)) in self.garbage.look(std::mem::take) {
                self.destroy(item);
            }
            for (_, p) in self
                .held
                .take()
                .into_iter()
                .flat_map(|h| h.into_inner().unwrap())
            {
                self.device.destroy_pipeline(p, None);
            }
            if let Some(b) = self.breadcrumbs.take() {
                self.destroy(Item::Buffer(b.raw));
            }
            if let Some(c) = self.classic_bind.take() {
                c.destroy(&self.device);
            }
            if let Some(h) = self.heaps.take() {
                self.destroy(Item::Buffer(h.resource.raw));
                self.destroy(Item::Buffer(h.sampler.raw));
            }
            for t in self.timelines.iter().flatten() {
                self.device.destroy_semaphore(t.semaphore, None);
            }
            for &s in self.host_timelines.get_mut().unwrap().iter() {
                self.device.destroy_semaphore(s, None);
            }
            self.device.destroy_semaphore(self.reclaimer.wake, None);
            ManuallyDrop::drop(&mut self.pools);
            self.device.destroy_device(None);
            self.messenger
                .0
                .destroy_debug_utils_messenger(self.messenger.1, None);
            self.instance.destroy_instance(None);
        }
    }
}

/// The GPU: memory, heaps, pipelines and queues. Cheap to clone; every clone is the same
/// device.
#[derive(Clone)]
pub struct Device {
    pub(crate) shared: Arc<Shared>,
    queues: Arc<[Option<Queue>; MAX_TIMELINES]>,
    pub(super) clusters: Arc<Clusters>,
    /// `None` only while [`Device::new`] builds it.
    empty_tlas: Option<Arc<EmptyTlas>>,
    /// Added to the flags of pipelines created through this handle.
    pub(super) creation_flags: vk::PipelineCreateFlags2,
    /// Last, so that it ends after the queues, which wait for their work.
    _reclaiming: Arc<Reclaiming>,
}

impl PartialEq for Device {
    /// Whether both handles are clones of one device.
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.shared, &other.shared)
    }
}

impl Eq for Device {}

/// One queue to create: its kind, family and index in the family.
struct QueuePlan {
    kind: QueueKind,
    family: u32,
    index: u32,
}

fn plan_queues(
    props: &[vk::QueueFamilyProperties],
    request: QueueRequest,
) -> Result<Vec<QueuePlan>, String> {
    let find = |want: vk::QueueFlags, avoid: vk::QueueFlags| {
        props
            .iter()
            .position(|p| p.queue_flags.contains(want) && !p.queue_flags.intersects(avoid))
            .map(|i| i as u32)
    };
    let render = find(
        vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
        vk::QueueFlags::empty(),
    )
    .ok_or("a graphics and compute queue family")?;
    let compute = find(vk::QueueFlags::COMPUTE, vk::QueueFlags::GRAPHICS).unwrap_or(render);
    let transfer = find(
        vk::QueueFlags::TRANSFER,
        vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
    )
    .unwrap_or(compute);
    let mut used = vec![0u32; props.len()];
    let mut plans = Vec::new();
    let mut take = |kind: QueueKind, family: u32| {
        // Kinds share queues where the family has too few.
        let index = used[family as usize] % props[family as usize].queue_count;
        used[family as usize] += 1;
        plans.push(QueuePlan {
            kind,
            family,
            index,
        });
    };
    take(QueueKind::Render, render);
    if request.present {
        take(QueueKind::Present, render);
    }
    if request.async_compute {
        take(QueueKind::Loading, compute);
    }
    if request.render_compute {
        take(QueueKind::Compute, compute);
    }
    if request.copy {
        take(QueueKind::Copy, transfer);
    }
    // On a queue it shared, a bind would wait for the other kind's work.
    let family = props[compute as usize];
    if request.async_compute
        && family.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)
        && used[compute as usize] < family.queue_count
    {
        plans.push(QueuePlan {
            kind: QueueKind::Bind,
            family: compute,
            index: used[compute as usize],
        });
    }
    Ok(plans)
}

/// Execution sets of compute and of mesh pipelines (task, mesh and pixel stages) can be
/// bound and run per sequence.
fn generated_stages(p: &vk::PhysicalDeviceDeviceGeneratedCommandsPropertiesEXT<'_>) -> bool {
    use vk::ShaderStageFlags as S;
    let want = S::COMPUTE | S::TASK_EXT | S::MESH_EXT | S::FRAGMENT;
    p.supported_indirect_commands_shader_stages.contains(want)
        && p.supported_indirect_commands_shader_stages_pipeline_binding
            .contains(want)
}

fn c_string(chars: &[c_char]) -> String {
    // SAFETY: Vulkan property strings are NUL-terminated within their arrays.
    unsafe { CStr::from_ptr(chars.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

impl Device {
    /// Creates the device: the first Vulkan 1.4 GPU (discrete first) with every required
    /// feature and extension. Fails naming the first missing item. The validation layer
    /// loads as [`DeviceDesc::validation`] says, and its messages are logged and counted
    /// ([`Device::validation_messages`]).
    pub fn new(desc: &DeviceDesc<'_>) -> Result<Device, Error> {
        let _zone = crate::zone!("create device");
        if let Diagnostics::Aftermath { dump_dir } = desc.diagnostics {
            super::aftermath::enable(dump_dir, desc.name).map_err(Error::Aftermath)?;
        }
        // SAFETY: loading the system Vulkan loader.
        let entry = unsafe { lye::Entry::load() }.map_err(|e| Error::Loader(e.to_string()))?;
        let messages = Box::<MessageCount>::default();
        #[cfg(feature = "nsight-perf")]
        let (perf_library, perf_instance) = desc
            .perf_counters
            .and_then(|c| perf::Library::load(&c, &entry))
            .unzip();
        let (instance, surface_extensions) = create_instance(
            &entry,
            desc,
            #[cfg(feature = "nsight-perf")]
            perf_instance.as_deref().unwrap_or_default(),
            &messages,
        )?;
        // Each guard destroys its handle if creation fails or panics before `Shared` owns it;
        // locals drop in reverse, so children go before their parents.
        // SAFETY: nothing else uses the instance.
        let instance = DropGuard::new(instance, |i| unsafe { i.destroy_instance(None) });
        let debug_instance = lye::ext::debug_utils::Instance::load(&entry, &instance);
        // SAFETY: the count outlives the messenger (both live in `Shared`).
        let messenger = unsafe {
            debug_instance.create_debug_utils_messenger(&messenger_info(&messages), None)
        }
        .map_err(Error::vk("vkCreateDebugUtilsMessengerEXT"))?;
        let messenger = DropGuard::new((debug_instance, messenger), |(d, m)| {
            // SAFETY: nothing else uses the messenger.
            unsafe { d.destroy_debug_utils_messenger(m, None) }
        });
        let mut requested = desc.requested_kernels()?;
        let (physical, selection) = pick_device(&instance, &surface_extensions, desc, requested)?;
        #[cfg(feature = "nsight-perf")]
        let (perf_library, perf_device) = perf_library
            .and_then(|l| l.device_extensions(&entry, &instance, physical, |e| selection.offers(e)))
            .unzip();
        let (device, plans, optional, extensions) = create_device(
            &instance,
            physical,
            desc,
            selection,
            #[cfg(feature = "nsight-perf")]
            perf_device.as_deref().unwrap_or_default(),
        )?;
        // SAFETY: nothing else uses the device.
        let device = DropGuard::new(device, |d| unsafe { d.destroy_device(None) });

        // SAFETY: the physical device belongs to the instance.
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let mut heap_props = vk::PhysicalDeviceDescriptorHeapPropertiesEXT::default();
        let mut as_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut rt_props = vk::PhysicalDeviceRayTracingPipelinePropertiesKHR::default();
        let mut reorder_props =
            vk::PhysicalDeviceRayTracingInvocationReorderPropertiesEXT::default();
        let mut cluster_props =
            vk::PhysicalDeviceClusterAccelerationStructurePropertiesNV::default();
        let mut ptlas_props =
            vk::PhysicalDevicePartitionedAccelerationStructurePropertiesNV::default();
        let mut decompress_props = vk::PhysicalDeviceMemoryDecompressionPropertiesEXT::default();
        let mut generated_props = vk::PhysicalDeviceDeviceGeneratedCommandsPropertiesEXT::default();
        let mut indirect_copy_props = vk::PhysicalDeviceCopyMemoryIndirectPropertiesKHR::default();
        let mut host_memory_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut coop_props = vk::PhysicalDeviceCooperativeVectorPropertiesNV::default();
        let mut v11_props = vk::PhysicalDeviceVulkan11Properties::default();
        let mut v13_props = vk::PhysicalDeviceVulkan13Properties::default();
        let mut mesh_props = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push(&mut v11_props)
            .push(&mut v13_props)
            .push(&mut mesh_props)
            .push(&mut heap_props)
            .push(&mut as_props)
            .push(&mut driver);
        if optional.clusters {
            props2 = (props2.push(&mut cluster_props))
                .push(&mut ptlas_props)
                .push(&mut reorder_props);
        }
        if optional.ray_dispatch {
            props2 = props2.push(&mut rt_props);
        }
        if optional.memory_decompression {
            props2 = props2.push(&mut decompress_props);
        }
        if optional.generated_commands {
            props2 = props2.push(&mut generated_props);
        }
        if optional.indirect_copy {
            props2 = props2.push(&mut indirect_copy_props);
        }
        if optional.host_memory {
            props2 = props2.push(&mut host_memory_props);
        }
        if optional.cooperative_vector {
            props2 = props2.push(&mut coop_props);
        }
        // SAFETY: every struct in the chain belongs to an enabled extension or core 1.4.
        unsafe { instance.get_physical_device_properties2(physical, &mut props2) };
        let props = props2.properties;
        let generated = optional.generated_commands && generated_stages(&generated_props);
        let host_memory = optional.host_memory
            && host_buffers_import(&instance, physical, optional.memory_decompression);
        heap_props.p_next = std::ptr::null_mut();
        rt_props.p_next = std::ptr::null_mut();
        let device_name = c_string(&props.device_name);

        let matrices = if optional.cooperative_matrix {
            coopmat::combinations(&entry, &instance, physical)
        } else {
            Vec::new()
        };
        let coop = if optional.cooperative_vector {
            let f = lye::nv::cooperative_vector::Instance::load(&entry, &instance);
            // SAFETY: the extension is enabled on this physical device.
            let n = unsafe { f.get_physical_device_cooperative_vector_properties_len(physical) }
                .unwrap_or(0);
            let mut out = vec![vk::CooperativeVectorPropertiesNV::default(); n];
            // SAFETY: as above, with room for `n` entries.
            let _ =
                unsafe { f.get_physical_device_cooperative_vector_properties(physical, &mut out) };
            out.iter()
                .map(|p| CooperativeVectorCombination {
                    input: component(p.input_type),
                    input_interpretation: component(p.input_interpretation),
                    matrix_interpretation: component(p.matrix_interpretation),
                    bias_interpretation: component(p.bias_interpretation),
                    result: component(p.result_type),
                    transpose: p.transpose != 0,
                })
                .collect()
        } else {
            Vec::new()
        };

        // SAFETY: the physical device belongs to the instance.
        let memory_props = unsafe { instance.get_physical_device_memory_properties(physical) };
        let mut family_list: Vec<u32> = plans.iter().map(|p| p.family).collect();
        family_list.sort_unstable();
        family_list.dedup();
        let usage = buffer_usage(optional.ray_dispatch, optional.memory_decompression);
        let (memory, rebar) = select_memory(
            &device,
            memory_props,
            &family_list,
            usage,
            !desc.force_staging,
        )
        .map_err(|m| features::unsupported(&device_name, m))?;

        #[cfg(feature = "nsight-perf")]
        let perf = DropGuard::new(
            perf_library.and_then(|l| Perf::new(l, &entry, &instance, physical, &device)),
            |p| {
                if let Some(p) = p {
                    p.shut_down();
                }
            },
        );
        if matches!(requested.debug, DebugInfo::Embedded | DebugInfo::Separate)
            && !optional.relaxed_extended
        {
            log::warn!(
                "{device_name} lacks VK_KHR_shader_relaxed_extended_instruction, so kernels carry \
                 line tables in place of {} debug info",
                requested.debug.name()
            );
            requested.debug = DebugInfo::Lines;
        }
        let p = &heap_props;
        let caps = Caps {
            kernels: requested.narrowed(Variant {
                micromaps: optional.omm,
                cooperative_vectors: !coop.is_empty(),
                cooperative_vector_training: !coop.is_empty()
                    && optional.cooperative_vector_training
                    && coop_props.cooperative_vector_training_float16_accumulation != 0,
                cluster_structures: optional.clusters,
                float_atomic_add: optional.float_atomic_add,
                asserts: optional.shader_abort,
                ..Variant::PLAIN
            }),
            device_name,
            cpu: props.device_type == vk::PhysicalDeviceType::CPU,
            driver: format!(
                "{} {}",
                c_string(&driver.driver_name),
                c_string(&driver.driver_info)
            ),
            rebar,
            staging_device_local: !desc.force_staging && memory.unified(),
            ray_dispatch: optional.ray_dispatch,
            lss: optional.lss,
            reorder: optional.clusters
                && reorder_props.ray_tracing_invocation_reorder_reordering_hint
                    == vk::RayTracingInvocationReorderModeEXT::REORDER,
            host_image_copy: optional.host_image_copy && rebar,
            memory_decompression: optional.memory_decompression,
            file_loads: false,
            host_memory_import: host_memory,
            occupancy_priority: optional.occupancy_priority,
            generated_commands: generated,
            omm: optional.omm,
            device_address_commands: optional.device_address_commands,
            indirect_copy: optional.indirect_copy
                && indirect_copy_props
                    .supported_queues
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE),
            unified_image_layouts: optional.unified_image_layouts,
            memory_priority: optional.memory_priority,
            shader_abort: optional.shader_abort,
            device_fault: optional.device_fault || optional.device_fault_ext,
            breadcrumbs: optional.buffer_marker,
            aftermath: optional.aftermath,
            cooperative_vector: coop,
            cooperative_matrix: matrices,
            shader_float8: optional.shader_float8,
            pass_statistics: true,
            calibrated_timestamps: optional.calibrated_timestamps,
            #[cfg(feature = "nsight-perf")]
            perf_counters: perf.is_some(),
            frame_boundary: optional.frame_boundary,
            pipeline_executable_info: optional.executable_info,
            conservative_raster: optional.conservative_raster,
            ray_tracing_validation: optional.ray_tracing_validation,
            present_wait: optional.present_wait,
            low_latency: optional.low_latency,
            present_metering: optional.present_metering,
            present_timing: optional.present_timing,
            hdr_metadata: optional.hdr_metadata,
            cluster: if optional.clusters {
                cluster_caps(
                    &cluster_props,
                    &ptlas_props,
                    optional.omm,
                    desc.max_partitions,
                )
            } else {
                clusters::caps(false, desc.max_partitions)
            },
            limits: Limits {
                max_image_slots: ((p.max_resource_heap_size - p.min_resource_heap_reserved_range)
                    / p.image_descriptor_size) as u32,
                max_sampler_slots: ((p.max_sampler_heap_size - p.min_sampler_heap_reserved_range)
                    / p.sampler_descriptor_size) as u32,
                timestamp_period_ns: props.limits.timestamp_period,
                max_shared_bytes: props.limits.max_compute_shared_memory_size,
                min_subgroup_size: v13_props.min_subgroup_size,
                max_subgroup_size: v13_props.max_subgroup_size,
                max_image_extent_2d: props.limits.max_image_dimension2_d,
                max_image_extent_cube: props.limits.max_image_dimension_cube,
                max_image_layers: props.limits.max_image_array_layers,
                max_color_targets: props.limits.max_color_attachments,
                max_mesh_draw_groups: mesh_props
                    .max_task_work_group_total_count
                    .min(mesh_props.max_mesh_work_group_total_count),
                ray_handle_bytes: rt_props.shader_group_handle_size
                    + if optional.ray_dispatch && !optional.clusters {
                        portable::HIT_HANDLE_BYTES as u32
                    } else {
                        0
                    },
                ray_handle_align: rt_props.shader_group_handle_alignment,
                ray_table_align: rt_props.shader_group_base_alignment,
                max_ray_record_stride: rt_props.max_shader_group_stride,
                max_ray_recursion: rt_props.max_ray_recursion_depth,
                upload_bytes: memory.heap_size(MemoryKind::Upload),
                sparse_bytes: props.limits.sparse_address_space_size,
                max_memory_allocations: props.limits.max_memory_allocation_count,
                host_import_align: if host_memory {
                    host_memory::import_align(
                        &device,
                        &family_list,
                        optional.memory_decompression,
                        host_memory_props.min_imported_host_pointer_alignment,
                    )
                } else {
                    0
                },
                max_decompress_regions: if optional.memory_decompression {
                    decompress_props
                        .max_decompression_indirect_count
                        .min(u64::from(u32::MAX)) as u32
                } else {
                    0
                },
                max_generated_pipelines: if generated {
                    generated_props.max_indirect_pipeline_count
                } else {
                    0
                },
                max_generated_sequences: if generated {
                    generated_props.max_indirect_sequence_count
                } else {
                    0
                },
            },
        };

        let mut timelines = DropGuard::new(
            <[Option<Timeline>; MAX_TIMELINES]>::default(),
            |timelines| {
                for t in timelines.iter().flatten() {
                    // SAFETY: nothing else uses the semaphore.
                    unsafe { device.destroy_semaphore(t.semaphore, None) };
                }
            },
        );
        for plan in &plans {
            timelines[plan.kind.index()] = Some(Timeline {
                semaphore: timeline_semaphore(&device)?,
                submitted: AtomicU64::new(0),
                issued: Issued::default(),
            });
        }

        let allocator = AllocatorDesc {
            entry: &entry,
            instance: &instance,
            physical,
            device: &device,
            api_version: vk::API_VERSION_1_4,
            name: &caps.device_name,
            memory_priority: optional.memory_priority,
        };
        let placement = placement_align(
            &device,
            &family_list,
            usage,
            props.limits.buffer_image_granularity,
        );
        // SAFETY: the handles are live, buffer device address and the named extensions are
        // enabled, and `Shared` drops the pools before the device.
        let pools = unsafe { Pools::new(&allocator, &memory, placement) }?;

        let compile_records = desc
            .compile_records
            .map(|path| {
                std::fs::File::options()
                    .append(true)
                    .create(true)
                    .open(path)
                    .map_err(|e| Error::Io {
                        path: path.to_path_buf(),
                        source: e.into(),
                    })
            })
            .transpose()?;
        let mut queue_handles = [None; MAX_TIMELINES];
        let mut families_by_kind = [0; MAX_TIMELINES];
        for plan in &plans {
            // SAFETY: the queue was requested at device creation.
            queue_handles[plan.kind.index()] =
                Some(unsafe { device.get_device_queue(plan.family, plan.index) });
            families_by_kind[plan.kind.index()] = plan.family;
        }
        let fault_fn = if optional.device_fault {
            Some(FaultFns::Khr(lye::khr::device_fault::Device::load(
                &instance, &device,
            )))
        } else if optional.device_fault_ext {
            Some(FaultFns::Ext(lye::ext::device_fault::Device::load(
                &instance, &device,
            )))
        } else {
            None
        };
        let reclaimer = Reclaimer::new(&device)?;
        let timelines = DropGuard::dismiss(timelines);
        #[cfg(feature = "nsight-perf")]
        let perf = DropGuard::dismiss(perf);
        let device = DropGuard::dismiss(device);
        let messenger = DropGuard::dismiss(messenger);
        let instance = DropGuard::dismiss(instance);
        let shared = Arc::new(Shared {
            heap_fn: lye::ext::descriptor_heap::Device::load(&instance, &device),
            accel_fn: lye::khr::acceleration_structure::Device::load(&instance, &device),
            native_clusters: optional
                .clusters
                .then(|| NativeClusters::load(&instance, &device)),
            clusters: OnceLock::new(),
            dac_fn: optional
                .device_address_commands
                .then(|| lye::khr::device_address_commands::Device::load(&instance, &device)),
            indirect_copy_fn: caps
                .indirect_copy
                .then(|| lye::khr::copy_memory_indirect::Device::load(&instance, &device)),
            decompress_fn: optional
                .memory_decompression
                .then(|| lye::ext::memory_decompression::Device::load(&instance, &device)),
            coop_fn: optional
                .cooperative_vector
                .then(|| lye::nv::cooperative_vector::Device::load(&instance, &device)),
            occupancy_fn: optional
                .occupancy_priority
                .then(|| lye::nv::compute_occupancy_priority::Device::load(&instance, &device)),
            generated_fn: generated
                .then(|| lye::ext::device_generated_commands::Device::load(&instance, &device)),
            host_memory_fn: host_memory
                .then(|| lye::ext::external_memory_host::Device::load(&instance, &device)),
            non_coherent_atom: props.limits.non_coherent_atom_size,
            max_allocation: v11_props.max_memory_allocation_size,
            max_buffer: v13_props.max_buffer_size,
            mesh_fn: lye::ext::mesh_shader::Device::load(&instance, &device),
            mesh_queries: optional.mesh_queries,
            rt_fn: optional
                .ray_dispatch
                .then(|| lye::khr::ray_tracing_pipeline::Device::load(&instance, &device)),
            deferred_fn: lye::khr::deferred_host_operations::Device::load(&instance, &device),
            debug_fn: lye::ext::debug_utils::Device::load(&instance, &device),
            calibrated_fn: optional
                .calibrated_timestamps
                .then(|| lye::khr::calibrated_timestamps::Device::load(&instance, &device)),
            exec_fn: optional.executable_info.then(|| {
                lye::khr::pipeline_executable_properties::Device::load(&instance, &device)
            }),
            present_fn: optional.surface.then(|| PresentFns {
                surface: lye::khr::surface::Instance::load(&entry, &instance),
                surface_extensions,
                caps2: lye::khr::get_surface_capabilities2::Instance::load(&entry, &instance),
                swapchain: lye::khr::swapchain::Device::load(&instance, &device),
                wait2: optional
                    .present_wait
                    .then(|| lye::khr::present_wait2::Device::load(&instance, &device)),
                latency: optional
                    .low_latency
                    .then(|| lye::nv::low_latency2::Device::load(&instance, &device)),
                hdr: optional
                    .hdr_metadata
                    .then(|| lye::ext::hdr_metadata::Device::load(&instance, &device)),
                timing: optional
                    .present_timing
                    .then(|| lye::ext::present_timing::Device::load(&instance, &device)),
            }),
            messenger,
            messages,
            held: caps.cpu.then(Mutex::default),
            caps,
            creations: Creations::default(),
            compile_records,
            recorded_hits: Mutex::default(),
            heap_props,
            as_scratch_align: as_props.min_acceleration_structure_scratch_offset_alignment,
            memory,
            pools: ManuallyDrop::new(pools),
            families: family_list,
            timelines,
            host_timelines: Mutex::default(),
            heaps: OnceLock::new(),
            reads_untaken: driver.driver_id == vk::DriverId::MESA_LLVMPIPE,
            buffers: RwLock::default(),
            freed: Mutex::default(),
            ledger: crate::memory::Ledger::default(),
            buffer_usage: usage,
            garbage: Garbage::default(),
            freeing: Default::default(),
            collecting: Mutex::default(),
            collected: AtomicU64::new(0),
            reclaimer,
            lists: Mutex::default(),
            sparse_binding: Mutex::default(),
            results: Mutex::default(),
            #[cfg(feature = "nsight-perf")]
            perf,
            calibration: Mutex::default(),
            gpu_zones: crate::profile::GpuZones::default(),
            checkpoint_fn: optional
                .checkpoints
                .then(|| lye::nv::device_diagnostic_checkpoints::Device::load(&instance, &device)),
            fault_fn,
            breadcrumbs: OnceLock::new(),
            trail: Mutex::default(),
            lost: OnceLock::new(),
            queue_handles,
            families_by_kind,
            extensions,
            classic_bind: OnceLock::new(),
            entry,
            instance,
            physical,
            device,
        });
        for (i, t) in shared.timelines.iter().enumerate() {
            if let Some(t) = t {
                name_object(
                    &shared.debug_fn,
                    t.semaphore,
                    &format!("orr {:?} timeline", QueueKind::ALL[i]),
                );
            }
        }
        let clusters = Arc::new(Clusters::default());
        let _ = shared.clusters.set(Arc::downgrade(&clusters));
        let mut queues: [Option<Queue>; MAX_TIMELINES] = Default::default();
        let mut raw_queues: HashMap<vk::Queue, Arc<Mutex<vk::Queue>>> = HashMap::new();
        for plan in &plans {
            let raw = shared.queue_handles[plan.kind.index()].expect("every planned queue");
            let raw = raw_queues
                .entry(raw)
                .or_insert_with(|| Arc::new(Mutex::new(raw)));
            let q = Queue::new(
                Arc::clone(&shared),
                Arc::clone(&clusters),
                plan.kind,
                plan.family,
                Arc::clone(raw),
                &families[plan.family as usize],
            );
            queues[plan.kind.index()] = Some(q);
        }
        let queues = Arc::new(queues);
        let reclaiming = Arc::new(Reclaiming::start(&shared, &queues)?);
        if optional.buffer_marker {
            let marker_fn = lye::amd::buffer_marker::Device::load(&shared.instance, &shared.device);
            let _ = shared
                .breadcrumbs
                .set(Breadcrumbs::new(&shared, marker_fn)?);
        }
        if optional.aftermath {
            super::aftermath::add_device(Arc::downgrade(&shared));
        } else if matches!(desc.diagnostics, Diagnostics::Aftermath { .. }) {
            log::warn!(
                "Aftermath asked for, but the device lacks diagnostics config or checkpoints"
            );
        }
        let heaps = Heaps::new(&shared, desc.image_heap_slots, desc.sampler_heap_slots)?;
        let _ = shared.heaps.set(heaps);
        let _ = shared.classic_bind.set(ClassicBind::new(&shared.device)?);
        let mut device = Device {
            shared,
            queues,
            clusters,
            empty_tlas: None,
            creation_flags: vk::PipelineCreateFlags2::empty(),
            _reclaiming: reclaiming,
        };
        device.empty_tlas = Some(Arc::new(build_empty_tlas(&device)?));
        for hooks in desc.hooks {
            hooks.device_created(&device.shared.raw_device());
        }
        log::info!(
            "device {} ({}): rebar {}, staging device-local {}, ray dispatch {} (reorder {}), omm {}, lss {}, address commands {}, indirect copy {}, cooperative vector combinations {}, cooperative matrix combinations {}, host image copy {}, decompression {}, occupancy priority {}, memory priority {} (pageable {}), generated commands {}, ray tracing validation {}, diagnostics {:?} (breadcrumbs {}, checkpoints {}, aftermath {}, device fault {})",
            device.shared.caps.device_name,
            device.shared.caps.driver,
            device.shared.caps.rebar,
            device.shared.caps.staging_device_local,
            device.shared.caps.ray_dispatch,
            device.shared.caps.reorder,
            optional.omm,
            optional.lss,
            optional.device_address_commands,
            device.shared.caps.indirect_copy,
            device.shared.caps.cooperative_vector.len(),
            device.shared.caps.cooperative_matrix.len(),
            device.shared.caps.host_image_copy,
            optional.memory_decompression,
            optional.occupancy_priority,
            optional.memory_priority,
            optional.pageable_memory,
            device.shared.caps.generated_commands,
            optional.ray_tracing_validation,
            desc.diagnostics,
            optional.buffer_marker,
            optional.checkpoints,
            optional.aftermath,
            device.shared.caps.device_fault,
        );
        host_memory::log_pointer_types(&device.shared);
        Ok(device)
    }

    /// What the device offers beyond orr's required set, and its limits.
    pub fn caps(&self) -> &Caps {
        &self.shared.caps
    }

    /// The queue of `kind`, if the device created one.
    pub fn queue(&self, kind: QueueKind) -> Option<&Queue> {
        self.queues[kind.index()].as_ref()
    }

    /// A handle to this device whose [`Device::create_compute_pipeline`],
    /// [`Device::create_ray_pipeline`] and [`Device::create_mesh_pipeline`] compile nothing: a
    /// pipeline in the driver's cache comes back at once, and any other returns
    /// [`crate::Error::CompileRequired`] without doing the work. So a thread that must not stall
    /// can find out whether a start is warm.
    pub fn cached_pipelines_only(&self) -> Device {
        Device {
            creation_flags: vk::PipelineCreateFlags2::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
            ..self.clone()
        }
    }

    /// Whether this is a handle from [`Self::cached_pipelines_only`].
    pub(super) fn compiles_nothing(&self) -> bool {
        (self.creation_flags).contains(vk::PipelineCreateFlags2::FAIL_ON_PIPELINE_COMPILE_REQUIRED)
    }

    /// Blocks until everything submitted so far, on every queue, has completed, then frees all
    /// memory that nothing uses any more, what workspaces have given back included.
    pub fn wait_submitted(&self, timeout: Duration) -> Result<(), Error> {
        self.shared.wait_submitted(timeout)?;
        self.shared.free_unused();
        Ok(())
    }

    /// Whether a call has reported the device lost.
    pub fn is_lost(&self) -> bool {
        self.shared.lost.get().is_some()
    }

    /// A TLAS with one inactive instance: every ray misses it. For kernels with nothing to
    /// trace; `Tlas(0)` is never traced.
    pub fn empty_tlas(&self) -> Tlas {
        let empty = self.empty_tlas.as_ref().expect("built in Device::new");
        empty.tlas.tlas()
    }

    /// Validation-layer and ray-tracing-validation warnings and errors reported so far, and
    /// PTLAS builds the debug check rejected among completed work.
    pub fn validation_messages(&self) -> u32 {
        self.shared.messages.get() + self.clusters.rejected()
    }
}

/// The instance, and the extensions of [`surface::EXTENSIONS`] and [`SURFACE_MAINTENANCE`] it has.
fn create_instance(
    entry: &lye::Entry,
    desc: &DeviceDesc<'_>,
    #[cfg(feature = "nsight-perf")] perf_extensions: &[CString],
    messages: &MessageCount,
) -> Result<(lye::Instance, Vec<&'static CStr>), Error> {
    // SAFETY: plain query.
    let exts = unsafe { entry.enumerate_instance_extension_properties(None) }
        .map_err(Error::vk("vkEnumerateInstanceExtensionProperties"))?;
    if has(&exts, lye::ext::debug_utils::NAME).is_none() {
        return Err(Error::Unsupported {
            device: "instance".into(),
            missing: "VK_EXT_debug_utils".into(),
        });
    }
    let mut ext_names = vec![lye::ext::debug_utils::NAME.as_ptr()];
    let mut surface_extensions = Vec::new();
    if desc.queues.present {
        for name in SURFACE_INSTANCE_EXTENSIONS {
            if has(&exts, name).is_none() {
                return Err(features::unsupported(
                    "instance",
                    name.to_string_lossy().into_owned(),
                ));
            }
            ext_names.push(name.as_ptr());
        }
        surface_extensions.extend(
            SURFACE_MAINTENANCE
                .into_iter()
                .map(|(of_instance, _)| of_instance)
                .chain(surface::EXTENSIONS)
                .filter(|name| has(&exts, name).is_some()),
        );
        ext_names.extend(surface_extensions.iter().map(|name| name.as_ptr()));
    }
    let hooked: Vec<CString> = (desc.hooks.iter())
        .flat_map(|h| h.instance_extensions(entry))
        .collect();
    #[cfg(feature = "nsight-perf")]
    let hooked = [hooked, perf_extensions.to_vec()].concat();
    for name in &hooked {
        if !exts
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(name.as_c_str()))
        {
            return Err(Error::Unsupported {
                device: "instance".into(),
                missing: name.to_string_lossy().into_owned(),
            });
        }
        // SAFETY: every entry points at a NUL-terminated name.
        let listed = |&p: &*const c_char| unsafe { CStr::from_ptr(p) } == name.as_c_str();
        if !ext_names.iter().any(listed) {
            ext_names.push(name.as_ptr());
        }
    }
    let full = desc.validation == Validation::Full;
    if full {
        require_validation_layer(entry)?;
        ext_names.push(lye::ext::layer_settings::NAME.as_ptr());
    }
    let layers = if full {
        &[VALIDATION_LAYER.as_ptr()][..]
    } else {
        &[]
    };
    let on = [vk::TRUE];
    let settings = FULL_VALIDATION.map(|name| {
        vk::LayerSettingEXT::default()
            .layer_name(VALIDATION_LAYER)
            .setting_name(name)
            .ty(vk::LayerSettingTypeEXT::BOOL32)
            .values(&on)
    });
    let mut layer_settings = vk::LayerSettingsCreateInfoEXT::default().settings(&settings);
    let name = CString::new(desc.name).unwrap_or_default();
    let app = vk::ApplicationInfo::default()
        .application_name(&name)
        .engine_name(c"orr")
        .api_version(vk::API_VERSION_1_4);
    let mut messenger = messenger_info(messages);
    let mut info = vk::InstanceCreateInfo::default()
        .application_info(&app)
        .enabled_layer_names(layers)
        .enabled_extension_names(&ext_names)
        .push(&mut messenger);
    if full {
        info = info.push(&mut layer_settings);
    }
    // SAFETY: valid create info; the messenger's count outlives the instance.
    let instance =
        unsafe { entry.create_instance(&info, None) }.map_err(Error::vk("vkCreateInstance"))?;
    Ok((instance, surface_extensions))
}

const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

/// The layer's settings [`Validation::Full`] turns on.
const FULL_VALIDATION: [&CStr; 2] = [c"validate_sync", c"gpuav_enable"];

/// Fails unless the Khronos validation layer is installed and takes `VK_EXT_layer_settings`.
fn require_validation_layer(entry: &lye::Entry) -> Result<(), Error> {
    let missing = |what: &str| Error::Unsupported {
        device: "instance".into(),
        missing: format!("{what}, which full validation needs"),
    };
    // SAFETY: plain query.
    let layers = unsafe { entry.enumerate_instance_layer_properties() }
        .map_err(Error::vk("vkEnumerateInstanceLayerProperties"))?;
    if !layers
        .iter()
        .any(|l| l.layer_name_as_c_str() == Ok(VALIDATION_LAYER))
    {
        return Err(missing("VK_LAYER_KHRONOS_validation"));
    }
    // SAFETY: plain query of a layer the loader lists.
    let exts = unsafe { entry.enumerate_instance_extension_properties(Some(VALIDATION_LAYER)) }
        .map_err(Error::vk("vkEnumerateInstanceExtensionProperties"))?;
    if !exts
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(lye::ext::layer_settings::NAME))
    {
        return Err(missing(
            "VK_EXT_layer_settings in VK_LAYER_KHRONOS_validation",
        ));
    }
    Ok(())
}

fn pick_device(
    instance: &lye::Instance,
    surface_extensions: &[&CStr],
    desc: &DeviceDesc<'_>,
    requested: Variant,
) -> Result<(vk::PhysicalDevice, Selection), Error> {
    // SAFETY: plain query.
    let mut devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(Error::vk("vkEnumeratePhysicalDevices"))?;
    // SAFETY: each handle came from this instance.
    let props = |p: vk::PhysicalDevice| unsafe { instance.get_physical_device_properties(p) };
    devices.retain(|&p| props(p).api_version >= vk::API_VERSION_1_4);
    devices.sort_by_key(|&p| props(p).device_type != vk::PhysicalDeviceType::DISCRETE_GPU);
    let mut first_failure = None;
    for p in devices {
        match features::select(instance, surface_extensions, p, desc, requested) {
            Ok(selection) => return Ok((p, selection)),
            Err(missing) => {
                first_failure.get_or_insert_with(|| {
                    features::unsupported(&c_string(&props(p).device_name), missing)
                });
            }
        }
    }
    Err(first_failure.unwrap_or(Error::NoDevice))
}

fn create_device(
    instance: &lye::Instance,
    physical: vk::PhysicalDevice,
    desc: &DeviceDesc<'_>,
    mut selection: Selection,
    #[cfg(feature = "nsight-perf")] perf_extensions: &[CString],
) -> Result<
    (
        lye::Device,
        Vec<QueuePlan>,
        features::Optional,
        Vec<CString>,
    ),
    Error,
> {
    // SAFETY: the physical device belongs to the instance.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    // SAFETY: as above.
    let name = c_string(&unsafe { instance.get_physical_device_properties(physical) }.device_name);
    let plans = plan_queues(&families, desc.queues).map_err(|m| features::unsupported(&name, m))?;
    let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
    for p in &plans {
        let n = counts.entry(p.family).or_default();
        *n = (*n).max(p.index + 1);
    }
    let priorities = [1.0f32; 16];
    let queue_infos: Vec<_> = counts
        .iter()
        .map(|(&family, &n)| {
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priorities[..n as usize])
        })
        .collect();
    let mut extensions: Vec<CString> = selection.extensions.iter().map(|&n| n.to_owned()).collect();
    #[cfg(feature = "nsight-perf")]
    for ext in perf_extensions {
        if !extensions.contains(ext) {
            extensions.push(ext.clone());
        }
    }
    for ext in (desc.hooks.iter()).flat_map(|h| h.device_extensions(instance, physical)) {
        if !selection.offers(&ext) {
            return Err(features::unsupported(
                &name,
                ext.to_string_lossy().into_owned(),
            ));
        }
        if !extensions.contains(&ext) {
            extensions.push(ext);
        }
    }
    let _hooked_features = selection.enable.hook(desc.hooks, physical);
    let ext_names: Vec<_> = extensions.iter().map(|n| n.as_ptr()).collect();
    let mut info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .enabled_extension_names(&ext_names);
    info.p_next = selection.enable.head();
    // SAFETY: the feature chain lives in `selection` and `_hooked_features` until the call
    // returns.
    let device = unsafe { instance.create_device(physical, &info, None) }
        .map_err(Error::vk("vkCreateDevice"))?;
    Ok((device, plans, selection.optional, extensions))
}

/// The memory-offset alignment and size granularity of large DeviceLocal and Upload blocks:
/// at least 64 KiB, the standard sparse tile size, at least a sparse buffer's page, and at
/// least `bufferImageGranularity`, so an image placed or a page bound inside a block never
/// shares a granule with a neighboring buffer.
fn placement_align(
    device: &lye::Device,
    families: &[u32],
    usage: vk::BufferUsageFlags2,
    granularity: u64,
) -> u64 {
    let mut usage = vk::BufferUsageFlags2CreateInfo::default().usage(usage);
    let info = buffer_info(1 << 20, families, &mut usage)
        .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY);
    let mut out = vk::MemoryRequirements2::default();
    // SAFETY: valid create info; sparse binding and residency are required features.
    unsafe {
        device.get_device_buffer_memory_requirements(
            &vk::DeviceBufferMemoryRequirements::default().create_info(&info),
            &mut out,
        );
    };
    out.memory_requirements
        .alignment
        .max(granularity)
        .max(64 << 10)
        .next_power_of_two()
}

/// Whether buffers of imported host memory's usage take host allocations.
fn host_buffers_import(
    instance: &lye::Instance,
    physical: vk::PhysicalDevice,
    decompression: bool,
) -> bool {
    let mut usage = host_memory::usage(decompression);
    let info = vk::PhysicalDeviceExternalBufferInfo::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlagBits::HOST_ALLOCATION_EXT)
        .push(&mut usage);
    let mut out = vk::ExternalBufferProperties::default();
    // SAFETY: the physical device belongs to the instance.
    unsafe { instance.get_physical_device_external_buffer_properties(physical, &info, &mut out) };
    out.external_memory_properties
        .external_memory_features
        .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
}

/// Memory requirements of the universal buffer and of optimal images decide the types.
fn select_memory(
    device: &lye::Device,
    props: vk::PhysicalDeviceMemoryProperties,
    families: &[u32],
    usage: vk::BufferUsageFlags2,
    allow_rebar: bool,
) -> Result<(MemoryTypes, bool), String> {
    let mut usage = vk::BufferUsageFlags2CreateInfo::default().usage(usage);
    let buffer = buffer_info(65536, families, &mut usage);
    let mut out = vk::MemoryRequirements2::default();
    // SAFETY: valid create info.
    unsafe {
        device.get_device_buffer_memory_requirements(
            &vk::DeviceBufferMemoryRequirements::default().create_info(&buffer),
            &mut out,
        );
    };
    let buffer_bits = out.memory_requirements.memory_type_bits;
    let mut image_bits = u32::MAX;
    for (format, usage) in [
        (
            Format::Rgba8Unorm,
            TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COLOR,
        ),
        (
            Format::D32Float,
            TextureUsage::SAMPLED | TextureUsage::DEPTH,
        ),
        (Format::Bc7Unorm, TextureUsage::SAMPLED),
    ] {
        let info = image_info(&TextureDesc::d2(format, 256, 256, usage), false, families);
        debug_assert_eq!(info.format, vk_format(format));
        let mut out = vk::MemoryRequirements2::default();
        // SAFETY: valid create info.
        unsafe {
            device.get_device_image_memory_requirements(
                &vk::DeviceImageMemoryRequirements::default().create_info(&info),
                &mut out,
            );
        };
        image_bits &= out.memory_requirements.memory_type_bits;
    }
    MemoryTypes::select(props, buffer_bits, image_bits, allow_rebar)
}
