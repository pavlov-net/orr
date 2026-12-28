//! How to create a device, alike on every backend.

use std::env::{self, VarError};
use std::ffi::CStr;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::{DeviceHooks, Diagnostics, Error, QueueRequest};

/// How to create a [`Device`](crate::Device). Fields only the Vulkan backend reads say so.
#[derive(Clone, Copy, Debug)]
pub struct DeviceDesc<'a> {
    /// Application name: reported to the Vulkan driver, and labels Metal's objects.
    pub name: &'a str,
    /// Extensions and features a library that records raw Vulkan commands needs. Vulkan only.
    pub hooks: Option<&'a dyn DeviceHooks>,
    /// The queues besides Render.
    pub queues: QueueRequest,
    /// Device-lost reports and crash dumps.
    pub diagnostics: Diagnostics<'a>,
    /// The checks the device runs on how it is used.
    pub validation: Validation,
    /// A directory that keeps compiled pipelines between runs, each in a Metal archive of its own.
    /// Metal only: a Vulkan driver keeps what a program compiled by itself, NVIDIA's by the file
    /// name of the program.
    ///
    /// The device reads a pipeline's file when the pipeline is first asked for, so the store's
    /// size costs only disk. A pipeline's file is written when the pipeline compiles, so nothing
    /// needs saving and a killed process keeps what it finished. Processes share it: one compiles
    /// a pipeline while the others wait for it, for as long as what they wait for hits. Files stay
    /// until the caller removes them, as [`trim_pipeline_store`] does; a file's modification time
    /// says when a pipeline last came from it. Under Metal's capture layer or shader validation it
    /// is not used.
    pub pipeline_store: Option<&'a Path>,
    /// A file the device adds a [`CompileRecord`](crate::CompileRecord) line to for each
    /// pipeline it compiles, and once for each it takes from the driver's cache, created if
    /// missing, so that processes sharing it each add their own. `None`: no file; the compiles
    /// are still logged. Vulkan only: Metal compiles in a service of its own, whose CPU time no
    /// thread here takes.
    pub compile_records: Option<&'a Path>,
    /// Optional extensions to leave off even when the device offers them; their
    /// [`Caps`](crate::Caps) stay false. Vulkan only.
    pub skip_extensions: &'a [&'a CStr],
    /// Reports [`Caps::lss`](crate::Caps::lss) false whatever the device offers, so callers build
    /// strands of triangles, as on a device without linear swept spheres.
    pub skip_lss: bool,
    /// Reports [`Caps::rebar`](crate::Caps::rebar),
    /// [`Caps::staging_device_local`](crate::Caps::staging_device_local) and
    /// [`Caps::host_image_copy`](crate::Caps::host_image_copy) false
    /// and, on Vulkan, puts [`MemoryKind::Upload`](crate::MemoryKind::Upload) in host memory
    /// whatever the device offers, so callers take the staging path, as on a discrete device
    /// without resizable BAR.
    pub force_staging: bool,
    /// Loads the Nsight Perf SDK and enables the extensions its range profiler needs, for
    /// counter sessions ([`crate::Caps::perf_counters`]).
    #[cfg(feature = "nsight-perf")]
    pub perf_counters: Option<crate::CounterDesc<'a>>,
    /// Image heap slots for sampled and storage image views, at most
    /// [`Limits::max_image_slots`](crate::Limits::max_image_slots).
    pub image_heap_slots: u32,
    /// Sampler heap slots, at most [`Limits::max_sampler_slots`](crate::Limits::max_sampler_slots).
    pub sampler_heap_slots: u32,
    /// Reports at most this many [`ClusterCaps::max_partitions`](crate::ClusterCaps), so a test
    /// reaches the limit with a small scene. `None`: what the device offers.
    pub max_partitions: Option<u32>,
    /// Whether the device reports cluster and partitioned acceleration structures. Off, it
    /// reports none ([`ClusterCaps::traced`](crate::ClusterCaps::traced) is false), as a device
    /// without them would: nothing builds an acceleration structure or traces a ray, and only
    /// views that trace nothing render.
    pub ray_tracing: bool,
    /// Links the stages of each ray tracing pipeline into every launch kernel statically, as
    /// the device does whenever Metal's capture layer is loaded, which can't link binary
    /// functions. Tests set it to run that path without a capture. Metal only.
    pub static_ray_linking: bool,
    /// The kernel code to ask for ([`ShaderModule::code`](crate::ShaderModule::code)); the
    /// device leaves out what it lacks ([`Caps::kernels`](crate::Caps::kernels)). `None`: what
    /// the environment asks for ([`Variant::requested`](orr_shaders::Variant::requested)).
    pub kernels: Option<orr_shaders::Variant>,
}

impl DeviceDesc<'_> {
    /// The kernel code to ask for: [`Self::kernels`], else what the environment asks for.
    pub(crate) fn requested_kernels(
        &self,
    ) -> Result<orr_shaders::Variant, orr_shaders::KernelError> {
        self.kernels
            .map_or_else(orr_shaders::Variant::requested, Ok)
    }
}

impl Default for DeviceDesc<'_> {
    /// An application named `orr` with the default queues, no diagnostics, the environment's
    /// validation, no store, 262,144 image slots and 1,024 sampler slots.
    fn default() -> Self {
        Self {
            name: "orr",
            hooks: None,
            queues: QueueRequest::default(),
            diagnostics: Diagnostics::Off,
            validation: Validation::Environment,
            pipeline_store: None,
            compile_records: None,
            skip_extensions: &[],
            skip_lss: false,
            force_staging: false,
            #[cfg(feature = "nsight-perf")]
            perf_counters: None,
            image_heap_slots: 262_144,
            sampler_heap_slots: 1024,
            max_partitions: None,
            ray_tracing: true,
            static_ray_linking: false,
            kernels: None,
        }
    }
}

impl DeviceDesc<'static> {
    /// The default, with the validation and diagnostics the environment asks for:
    ///
    /// - `ORR_VALIDATION=full` for [`Validation::Full`].
    /// - `ORR_DIAGNOSTICS=checkpoints` for [`Diagnostics::Checkpoints`].
    /// - `ORR_DIAGNOSTICS=aftermath` for [`Diagnostics::Aftermath`], with its dumps in the
    ///   directory `ORR_AFTERMATH_DIR`, which it needs.
    /// - `ORR_CAPTURE=1` for [`Diagnostics::Capture`], which excludes `ORR_DIAGNOSTICS`; `0` is the
    ///   same as unset.
    ///
    /// Fails on a value they don't take.
    pub fn from_env() -> Result<Self, Error> {
        Ok(Self {
            validation: requested_validation()?,
            diagnostics: requested_diagnostics()?,
            ..Self::default()
        })
    }
}

/// What `ORR_VALIDATION` asks for.
fn requested_validation() -> Result<Validation, Error> {
    match variable("ORR_VALIDATION")?.as_deref() {
        None => Ok(Validation::Environment),
        Some("full") => Ok(Validation::Full),
        Some(value) => Err(not_taken("ORR_VALIDATION", value, "full")),
    }
}

/// What `ORR_DIAGNOSTICS` and `ORR_CAPTURE` ask for.
fn requested_diagnostics() -> Result<Diagnostics<'static>, Error> {
    let diagnostics = match variable("ORR_DIAGNOSTICS")?.as_deref() {
        None => Diagnostics::Off,
        Some("checkpoints") => Diagnostics::Checkpoints,
        Some("aftermath") => {
            let dir = env::var_os("ORR_AFTERMATH_DIR").filter(|dir| !dir.is_empty());
            let dir = PathBuf::from(dir.ok_or_else(|| {
                Error::Environment("ORR_DIAGNOSTICS=aftermath needs ORR_AFTERMATH_DIR".into())
            })?);
            Diagnostics::Aftermath {
                dump_dir: Box::leak(dir.into_boxed_path()),
            }
        }
        Some(value) => {
            return Err(not_taken(
                "ORR_DIAGNOSTICS",
                value,
                "checkpoints or aftermath",
            ));
        }
    };
    match variable("ORR_CAPTURE")?.as_deref() {
        None | Some("0") => Ok(diagnostics),
        Some("1") if diagnostics == Diagnostics::Off => Ok(Diagnostics::Capture),
        Some("1") => Err(Error::Environment(
            "ORR_CAPTURE=1 excludes ORR_DIAGNOSTICS".into(),
        )),
        Some(value) => Err(not_taken("ORR_CAPTURE", value, "0 or 1")),
    }
}

/// The environment variable `name`, if it is set.
fn variable(name: &str) -> Result<Option<String>, Error> {
    match env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(VarError::NotPresent) => Ok(None),
        Err(e) => Err(Error::Environment(format!("{name}: {e}"))),
    }
}

fn not_taken(name: &str, value: &str, takes: &str) -> Error {
    Error::Environment(format!("{name} is {value:?}, but takes {takes}"))
}

/// The checks a device runs on how it is used. Their messages are logged and counted
/// ([`Device::validation_messages`](crate::Device::validation_messages)).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Validation {
    /// What the environment enables. On Vulkan the layer loads only when `VK_INSTANCE_LAYERS`
    /// or vkconfig names it, with the settings they give; on Metal, what `MTL_DEBUG_LAYER` and
    /// `MTL_SHADER_VALIDATION` ask for.
    #[default]
    Environment,
    /// Every check there is, slow. On Vulkan the Khronos validation layer loads with
    /// synchronization and GPU-assisted validation, set through `VK_EXT_layer_settings`, and
    /// `VK_NV_ray_tracing_validation` is enabled, which the driver offers only when
    /// `NV_ALLOW_RAYTRACING_VALIDATION=1` is in the environment (Aftermath hides it, so with
    /// [`Diagnostics::Aftermath`] it stays off). On Metal every pipeline compiles with shader
    /// validation, and API validation needs `MTL_DEBUG_LAYER=1` in the environment, because
    /// Metal offers no other switch. Creation fails naming whichever of these is missing,
    /// except ray tracing validation when [`DeviceDesc::skip_extensions`] names its extension.
    /// `VK_EXT_device_generated_commands` stays off, since GPU-assisted validation can't
    /// instrument its pipelines, so [`Caps::generated_commands`](crate::Caps::generated_commands)
    /// is false.
    Full,
}

/// Removes the files of the pipeline store at `dir` that nothing has used for longer than
/// `max_age`, then those used longest ago until the rest hold at most `max_bytes`. A file's
/// modification time says when a pipeline last came from it. A missing `dir` is an empty store.
/// A file the OS won't remove, as Windows won't one another process holds open, stays; one
/// removed while another process uses the store is only a miss there.
pub fn trim_pipeline_store(dir: &Path, max_age: Duration, max_bytes: u64) -> Result<(), Error> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => {
            return Err(Error::Io {
                path: dir.to_path_buf(),
                source: e,
            });
        }
    };
    // An entry whose metadata is gone was removed since the listing.
    let files = entries
        .flatten()
        .filter_map(|entry| {
            let meta = entry.metadata().ok()?;
            Some((meta.modified().ok()?, meta.len(), entry.path()))
        })
        .collect();
    orr_shaders::lru::trim(files, max_age, max_bytes);
    Ok(())
}
