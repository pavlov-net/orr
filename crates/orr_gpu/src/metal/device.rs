use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};
use std::time::Duration;

use objc2::available;
use objc2::rc::autoreleasepool;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTL4PipelineDescriptor, MTL4PipelineOptions, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLGPUFamily, MTLLibrary, MTLResidencySet, MTLResidencySetDescriptor, MTLShaderValidation,
    MTLSharedEvent,
};

use orr_memory::HeapPool;

use super::accel;
use super::cache::{Compiler, PipelineCache, new_compiler};
use super::heap::Bindings;
use super::queue::{Queue, TimestampRing, Unresolved};
use super::reclaim::{Reclaimer, Reclaiming};
use super::{Buffers, Garbage, MAX_TIMELINES, Obj, Release, Timeline, lock};
use crate::accel::{EmptyTlas, build_empty_tlas};
use crate::clusters::{self, Clusters};
use crate::reclaim::Progress;
use crate::{
    Caps, DeviceDesc, Diagnostics, Error, Limits, MemoryUsage, PassResult, QueueKind,
    TimelinePoint, Tlas, Validation,
};

/// Additions to device creation. Metal devices take none, so the trait has no methods here.
pub trait DeviceHooks {}

impl std::fmt::Debug for dyn DeviceHooks + '_ {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DeviceHooks")
    }
}

/// What every handle of one device shares.
pub(crate) struct Shared {
    pub(super) device: Obj<ProtocolObject<dyn MTLDevice>>,
    /// Compiles the backend's own kernels, which the pipeline store doesn't hold, and every
    /// pipeline where there is no store.
    pub(super) compiler: Obj<Compiler>,
    pub(super) pipeline_cache: PipelineCache,
    /// Ray pipelines link their stages statically: under Metal's capture layer
    /// ([`super::cache::capture_layer`]), or when
    /// [`DeviceDesc::static_ray_linking`] asks.
    pub(super) static_ray_linking: bool,
    /// Every allocation; committed before a submit when `dirty`.
    pub(super) residency: Mutex<Residency>,
    /// Indexed by [`QueueKind`].
    pub(super) timelines: [Timeline; MAX_TIMELINES],
    /// The events of [`HostTimeline`]s, whose points' timelines count on from
    /// `MAX_TIMELINES`. Kept with the device.
    ///
    /// [`HostTimeline`]: super::HostTimeline
    pub(super) host_timelines: Mutex<Vec<Obj<ProtocolObject<dyn MTLSharedEvent>>>>,
    pub(super) garbage: Garbage,
    pub(super) reclaimer: Reclaimer,
    /// Command lists that releases deferred while they are open wait for.
    pub(super) lists: Mutex<crate::queue::OpenLists>,
    /// Held while releases run, so that an allocation that needs their memory comes after them.
    pub(super) collecting: Mutex<()>,
    /// How many times some releases ran.
    pub(crate) collected: AtomicU64,
    pub(super) buffers: Mutex<Buffers>,
    /// The heaps `gpu_malloc` places buffers in, by [`MemoryKind`](crate::MemoryKind).
    pub(super) heaps: [Mutex<HeapPool>; crate::MemoryKind::ALL.len()],
    /// Live `gpu_malloc` memory and textures of their own by label and kind.
    pub(super) ledger: crate::memory::Ledger,
    /// Textures with memory of their own, outside the heaps.
    pub(super) own_textures: Mutex<MemoryUsage>,
    /// Heaps the pools have created so far.
    pub(super) device_allocations: AtomicU64,
    /// Bytes of freed buffers' heaps of their own whose release waits for the GPU.
    pub(super) freeing: AtomicU64,
    /// The passes of submits whose timings have yet to be read.
    pub(super) unresolved: Mutex<Vec<Unresolved>>,
    /// Pass results by the point of their submit, oldest first.
    pub(super) results: Mutex<VecDeque<(TimelinePoint, Vec<PassResult>)>>,
    pub(super) timestamps: TimestampRing,
    /// What stands in for cluster and partitioned acceleration structures, while the [`Device`]
    /// is held.
    pub(crate) clusters: OnceLock<Weak<Clusters>>,
    pub(super) accel_kernels: OnceLock<accel::Kernels>,
    /// What every ray tracing pipeline shares, made by the first.
    pub(super) ray: OnceLock<super::ray::RayShared>,
    /// Command buffers that completed with an error.
    pub(super) gpu_errors: AtomicU32,
    /// The IO command queue of file loads, made by the first `Device::open_io_file`.
    pub(super) io: OnceLock<super::io::IoQueue>,
    /// Metal libraries by the hash that names them (a module's own by the module's hash, a
    /// reload's by its contents') and their kind.
    pub(super) libraries: Mutex<HashMap<(u64, super::pipeline::LibraryKind), Obj<Library>>>,
    pub(super) bindings: Bindings,
    pub(crate) caps: Caps,
    /// Every pipeline compiles with Metal shader validation ([`Validation::Full`]).
    shader_validation: bool,
}

type Library = ProtocolObject<dyn MTLLibrary>;

pub(super) struct Residency {
    pub(super) set: Obj<ProtocolObject<dyn MTLResidencySet>>,
    pub(super) dirty: bool,
}

impl Shared {
    /// Turns on shader validation in `desc` when the device validates everything.
    pub(super) fn validate_shaders(&self, desc: &MTL4PipelineDescriptor) {
        if self.shader_validation {
            let options = MTL4PipelineOptions::new();
            options.setShaderValidation(MTLShaderValidation::Enabled);
            desc.setOptions(Some(&options));
        }
    }

    /// Runs `release` once everything submitted so far has completed and every command list
    /// open now has resolved: the lists may have recorded uses of what it releases.
    pub(super) fn defer(&self, release: Release) {
        self.defer_at(self.submitted_progress(), release);
    }

    /// Everything submitted so far, and the lists open now.
    pub(crate) fn submitted_progress(&self) -> Progress {
        let lists = lock(&self.lists).next();
        Progress {
            queues: self.submitted(),
            lists,
        }
    }

    /// The last value of `timeline`, a queue's, that has completed.
    pub(super) fn completed(&self, timeline: u32) -> u64 {
        let unreported = self.file_loads_unreported(timeline);
        (self.timelines[timeline as usize].completed()).min(unreported - 1)
    }

    /// What the GPU has completed so far.
    pub(crate) fn completed_progress(&self) -> Progress {
        let queues = std::array::from_fn(|i| self.completed(i as u32));
        Progress {
            queues,
            lists: lock(&self.lists).first_unresolved(&queues),
        }
    }

    /// Runs `release` once `value` of `timeline` has completed.
    pub(super) fn defer_until(&self, timeline: u32, value: u64, release: Release) {
        self.defer_at(Progress::at(TimelinePoint { timeline, value }), release);
    }

    /// Runs `release` once the GPU has come to `after`.
    pub(super) fn defer_at(&self, after: Progress, release: Release) {
        self.garbage.push(after, release);
        self.reclaim_later();
    }

    pub(super) fn submitted(&self) -> [u64; MAX_TIMELINES] {
        std::array::from_fn(|i| self.timelines[i].submitted.load(Ordering::Acquire))
    }

    /// Runs the releases whose points have completed, and those they queue in turn, such as
    /// a finished list's allocations, which free once what was submitted when they dropped has.
    pub(crate) fn collect(&self) {
        let _collecting = lock(&self.collecting);
        self.run_releases(&self.completed_progress());
    }

    /// As [`Self::collect`], which leaves nothing that is due.
    pub(crate) fn collect_all(&self) {
        self.collect();
    }

    /// Runs the releases that the GPU has come to, `done`, and those they queue in turn.
    fn run_releases(&self, done: &Progress) {
        autoreleasepool(|_| {
            loop {
                let due: Vec<_> = (self.garbage).look(|items| {
                    items
                        .extract_if(.., |(after, _)| done.reaches(after))
                        .collect()
                });
                if due.is_empty() {
                    break;
                }
                for (_, release) in due {
                    release(self);
                }
                self.collected.fetch_add(1, Ordering::Release);
            }
        });
    }

    /// Drops what stands in for cluster acceleration structures in `[start, end)`, memory being
    /// freed.
    pub(super) fn forget_clusters(&self, start: u64, end: u64) {
        if let Some(clusters) = self.clusters.get().and_then(Weak::upgrade) {
            clusters.forget(start, end);
        }
    }

    /// The event behind `timeline`: a queue's or a host timeline's.
    pub(super) fn event(&self, timeline: u32) -> Obj<ProtocolObject<dyn MTLSharedEvent>> {
        match self.timelines.get(timeline as usize) {
            Some(t) => t.event.clone(),
            None => lock(&self.host_timelines)[timeline as usize - MAX_TIMELINES].clone(),
        }
    }

    /// Makes the allocations added or removed since the last commit resident for the next
    /// submits. The set stays as it is while the guard lives: a residency set isn't thread-safe,
    /// and a queue reads its sets as it commits.
    pub(super) fn commit_residency(&self) -> MutexGuard<'_, Residency> {
        let mut r = lock(&self.residency);
        if r.dirty {
            r.set.commit();
            r.dirty = false;
        }
        r
    }
}

impl Drop for Shared {
    /// Runs what is left to release. The queues, which hold the shared state, are gone, and each
    /// waited for its work.
    fn drop(&mut self) {
        self.run_releases(&Progress {
            queues: [u64::MAX; MAX_TIMELINES],
            lists: u64::MAX,
        });
    }
}

/// The GPU: memory, heaps, pipelines and queues. Cheap to clone; every clone is the same
/// device.
#[derive(Clone)]
pub struct Device {
    pub(crate) shared: Arc<Shared>,
    pub(super) clusters: Arc<Clusters>,
    queues: Arc<[Option<Queue>; MAX_TIMELINES]>,
    /// Built in [`Device::new`]; outside `Shared`, since it holds the shared state itself.
    empty_tlas: Arc<OnceLock<EmptyTlas>>,
    /// Pipelines come only from this session or the store: [`Device::cached_pipelines_only`].
    pub(super) cached_only: bool,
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

impl Device {
    /// The system's default GPU, which must support Metal 4 and filter 32-bit floats, on an
    /// OS that loads Metal 4.1 libraries.
    pub fn new(desc: &DeviceDesc<'_>) -> Result<Device, Error> {
        let _zone = crate::zone!("create device");
        let device = MTLCreateSystemDefaultDevice().ok_or(Error::NoDevice)?;
        let name = device.name().to_string();
        if !device.supportsFamily(MTLGPUFamily::Metal4) {
            return Err(Error::Unsupported {
                device: name,
                missing: "Metal 4".to_owned(),
            });
        }
        // The kernels are MSL 4.1 libraries, which OS releases before 27 do not load.
        if !available!(ios = 27.0, macos = 27.0, tvos = 27.0, visionos = 27.0) {
            return Err(Error::Unsupported {
                device: name,
                missing: "an OS release 27 or later, to load Metal 4.1 libraries".to_owned(),
            });
        }
        // Float height maps are R32Float, read through the material's linear sampler.
        if !device.supports32BitFloatFiltering() {
            return Err(Error::Unsupported {
                device: name,
                missing: "filtering of 32-bit float textures".to_owned(),
            });
        }
        if desc.diagnostics != Diagnostics::Off {
            log::warn!(
                "{:?} asked for, which changes nothing on Metal",
                desc.diagnostics
            );
        }
        let full = desc.validation == Validation::Full;
        // Metal reads it as it loads; no call turns API validation on.
        if full && std::env::var_os("MTL_DEBUG_LAYER").is_none_or(|v| v != "1") {
            return Err(Error::Unsupported {
                device: name,
                missing: "API validation, which full validation needs (set MTL_DEBUG_LAYER=1)"
                    .to_owned(),
            });
        }
        let capture_layer = super::cache::capture_layer();
        let shader_validation = full || shader_validation_asked();
        let store_path =
            super::cache::usable_path(desc.pipeline_store, capture_layer, shader_validation);
        let compiler = new_compiler(&device, None)?;
        let device = Obj(device);
        let pipeline_cache = PipelineCache::open(&device, &compiler, store_path, shader_validation);
        let residency_desc = MTLResidencySetDescriptor::new();
        residency_desc.setLabel(Some(&NSString::from_str(desc.name)));
        let set = device
            .newResidencySetWithDescriptor_error(&residency_desc)
            .map_err(|e| metal_error("newResidencySetWithDescriptor", &e))?;
        let timelines = std::array::from_fn(|_| {
            Timeline::new(Obj(device.newSharedEvent().expect("newSharedEvent")))
        });
        let requested = desc.requested_kernels()?;
        let caps = caps(&device, desc, requested);
        let timestamps = TimestampRing::new(&device)?;
        let bindings = Bindings::new(&device, desc)?;
        let heaps = super::memory::heap_pools(&device).map(Mutex::new);
        let shared = Arc::new(Shared {
            device,
            compiler,
            pipeline_cache,
            static_ray_linking: capture_layer || desc.static_ray_linking,
            residency: Mutex::new(Residency {
                set: Obj(set),
                dirty: true,
            }),
            timelines,
            host_timelines: Mutex::default(),
            garbage: Garbage::default(),
            reclaimer: Reclaimer::new(),
            lists: Mutex::default(),
            collecting: Mutex::default(),
            collected: AtomicU64::new(0),
            buffers: Mutex::default(),
            heaps,
            ledger: crate::memory::Ledger::default(),
            own_textures: Mutex::default(),
            device_allocations: AtomicU64::new(0),
            freeing: AtomicU64::new(0),
            unresolved: Mutex::default(),
            results: Mutex::default(),
            timestamps,
            clusters: OnceLock::new(),
            accel_kernels: OnceLock::new(),
            ray: OnceLock::new(),
            gpu_errors: AtomicU32::new(0),
            io: OnceLock::new(),
            libraries: Mutex::default(),
            bindings,
            caps,
            shader_validation: full,
        });
        bindings_resident(&shared);
        let clusters = Arc::new(Clusters::default());
        let _ = shared.clusters.set(Arc::downgrade(&clusters));
        let q = desc.queues;
        let wanted = [
            true,
            q.render_compute,
            q.async_compute,
            q.copy,
            q.present,
            q.async_compute,
        ];
        let mut queues: [Option<Queue>; MAX_TIMELINES] = Default::default();
        for (kind, slot) in QueueKind::ALL.into_iter().zip(&mut queues) {
            if wanted[kind as usize] {
                *slot = Some(Queue::new(&shared, &clusters, kind)?);
            }
        }
        let queues = Arc::new(queues);
        let reclaiming = Arc::new(Reclaiming::start(&shared, &queues));
        let device = Device {
            shared,
            clusters,
            queues,
            empty_tlas: Arc::default(),
            cached_only: false,
            _reclaiming: reclaiming,
        };
        let empty = build_empty_tlas(&device)?;
        let _ = device.empty_tlas.set(empty);
        Ok(device)
    }

    /// What the device offers beyond orr's required set, and its limits.
    pub fn caps(&self) -> &Caps {
        &self.shared.caps
    }

    /// The queue of `kind`, if the device created it.
    pub fn queue(&self, kind: QueueKind) -> Option<&Queue> {
        self.queues[kind as usize].as_ref()
    }

    /// A handle to the same device whose pipeline creation compiles nothing: a pipeline this
    /// session or the pipeline store does not hold fails with [`Error::CompileRequired`].
    pub fn cached_pipelines_only(&self) -> Device {
        Device {
            cached_only: true,
            ..self.clone()
        }
    }

    /// Blocks until everything submitted so far, on every queue, has completed, then frees all
    /// memory that nothing uses any more, what workspaces have given back included.
    pub fn wait_submitted(&self, timeout: Duration) -> Result<(), Error> {
        let submitted = self.shared.submitted();
        for (i, (t, value)) in self.shared.timelines.iter().zip(submitted).enumerate() {
            let ms = timeout.as_millis().try_into().unwrap_or(u64::MAX);
            let point = TimelinePoint {
                timeline: i as u32,
                value,
            };
            if !t.event.waitUntilSignaledValue_timeoutMS(value, ms)
                || !self.shared.file_loads_reported(point, timeout)
            {
                return Err(Error::Timeout);
            }
        }
        self.shared.free_unused();
        Ok(())
    }

    /// Whether a call has reported the device lost; Metal reports no loss.
    pub fn is_lost(&self) -> bool {
        false
    }

    /// A TLAS with one inactive instance: every ray misses it. For kernels with nothing to
    /// trace; `Tlas(0)` is never traced.
    pub fn empty_tlas(&self) -> Tlas {
        self.empty_tlas
            .get()
            .expect("built in Device::new")
            .tlas
            .tlas()
    }

    /// Command buffers the GPU failed: a fault or a validation error, each logged with
    /// Metal's description as it completes; PTLAS builds the debug check rejected among
    /// completed work; and the checks of `ASSERTS` builds' ray tracing launches that failed.
    pub fn validation_messages(&self) -> u32 {
        let rays = self
            .shared
            .ray
            .get()
            .map_or_default(super::ray::RayShared::failures);
        self.shared.gpu_errors.load(Ordering::Relaxed) + self.clusters.rejected() + rays
    }
}

/// Whether the environment asks Metal to validate every shader.
fn shader_validation_asked() -> bool {
    std::env::var_os("MTL_SHADER_VALIDATION").is_some_and(|v| v != "0")
}

/// Adds the binding tables to the residency set.
fn bindings_resident(shared: &Shared) {
    let r = lock(&shared.residency);
    for buffer in shared.bindings.buffers() {
        r.set.addAllocation(ProtocolObject::from_ref(&**buffer));
    }
}

pub(super) fn metal_error(call: &'static str, e: &objc2_foundation::NSError) -> Error {
    Error::Metal {
        call,
        message: e.localizedDescription().to_string(),
    }
}

fn caps(
    device: &ProtocolObject<dyn MTLDevice>,
    desc: &DeviceDesc<'_>,
    requested: orr_shaders::Variant,
) -> Caps {
    let working_set = device.recommendedMaxWorkingSetSize();
    // Intersection function buffers, which ray tracing pipelines trace through, are Apple9's.
    let rays = device.supportsFamily(MTLGPUFamily::Apple9);
    let kernels = requested.on_metal();
    Caps {
        kernels,
        device_name: device.name().to_string(),
        cpu: false,
        driver: "Metal 4".to_owned(),
        rebar: !desc.force_staging,
        staging_device_local: !desc.force_staging,
        host_image_copy: false,
        memory_decompression: false,
        file_loads: true,
        host_memory_import: false,
        occupancy_priority: false,
        generated_commands: false,
        ray_dispatch: rays,
        // Launch kernels sort each threadgroup's invokes (`orr_shaders.pipeline`).
        reorder: rays,
        lss: !desc.skip_lss,
        omm: kernels.micromaps,
        device_address_commands: false,
        indirect_copy: false,
        unified_image_layouts: true,
        memory_priority: false,
        shader_abort: false,
        device_fault: false,
        breadcrumbs: false,
        aftermath: false,
        cooperative_vector: Vec::new(),
        cooperative_matrix: Vec::new(),
        shader_float8: false,
        pass_statistics: false,
        calibrated_timestamps: true,
        frame_boundary: false,
        pipeline_executable_info: false,
        conservative_raster: false,
        ray_tracing_validation: false,
        // Presented handlers report each drawable's present.
        present_wait: desc.queues.present,
        low_latency: false,
        // Batches pace their presents with `presentAfterMinimumDuration`.
        present_metering: desc.queues.present,
        present_timing: false,
        // `CAEDRMetadata` on the layer.
        hdr_metadata: desc.queues.present,
        cluster: clusters::caps(kernels.micromaps, desc.max_partitions),
        limits: Limits {
            max_image_slots: desc.image_heap_slots,
            max_sampler_slots: desc.sampler_heap_slots,
            timestamp_period_ns: 1.0,
            max_shared_bytes: device.maxThreadgroupMemoryLength() as u32,
            // The SIMD-groups of every Apple GPU.
            min_subgroup_size: 32,
            max_subgroup_size: 32,
            max_image_extent_2d: 16384,
            max_image_extent_cube: 16384,
            max_image_layers: 2048,
            max_color_targets: 8,
            // Metal's feature tables name no such total for mesh grids that this was checked
            // against, so draws keep to the least `VK_EXT_mesh_shader` guarantees.
            max_mesh_draw_groups: 1 << 22,
            ray_handle_bytes: if rays { super::ray::HANDLE_BYTES } else { 0 },
            ray_handle_align: if rays { super::ray::HANDLE_ALIGN } else { 0 },
            ray_table_align: if rays { super::ray::TABLE_ALIGN } else { 0 },
            max_ray_record_stride: if rays {
                super::ray::MAX_RECORD_STRIDE
            } else {
                0
            },
            // Traces nest through stage calls, as deep as the pipeline's call depth: the most
            // Vulkan allows.
            max_ray_recursion: if rays { 31 } else { 0 },
            upload_bytes: working_set,
            sparse_bytes: u64::MAX,
            max_buffer_bytes: u64::MAX,
            max_memory_allocations: u32::MAX,
            max_decompress_regions: 0,
            max_generated_pipelines: 0,
            max_generated_sequences: 0,
            host_import_align: 0,
        },
    }
}
