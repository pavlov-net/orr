//! How to create a device, alike on every backend.

use std::ffi::CStr;
use std::io::ErrorKind;
use std::path::Path;
use std::time::{Duration, SystemTime};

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
    /// The file of the pipeline cache every pipeline compiles through (a `VkPipelineCache`,
    /// or Metal pipeline archives): read at creation, written by
    /// [`Device::save_pipeline_cache`](crate::Device::save_pipeline_cache). Loading it sets its
    /// modification time, so a directory of cache files trims as a pipeline store does. `None`:
    /// no cache beyond the driver's own.
    pub pipeline_cache: Option<&'a Path>,
    /// A directory holding each pipeline's compiled code in a file of its own, which takes the
    /// place of [`Self::pipeline_cache`]. The device reads a pipeline's file when the pipeline is
    /// first asked for, so the store's size costs only disk. A pipeline's file is written when the
    /// pipeline compiles, so nothing needs saving and a killed process keeps what it finished.
    /// Processes share it: one compiles a pipeline while the others wait for it, for as long as
    /// what they wait for hits. Files stay until the caller removes them, as
    /// [`trim_pipeline_store`] does; a file's modification time says when a pipeline last came
    /// from it. Vulkan only.
    pub pipeline_store: Option<&'a Path>,
    /// A file the device adds a [`CompileRecord`](crate::CompileRecord) line to for each
    /// pipeline it compiles, and once for each pipeline it takes from a cache, created if
    /// missing, so that processes sharing it each add their own. `None`: no file; the compiles
    /// are still logged. Vulkan only: Metal compiles in a service of its own, whose CPU time no
    /// thread here takes.
    pub compile_records: Option<&'a Path>,
    /// Optional extensions to leave off even when the device offers them; their
    /// [`Caps`](crate::Caps) stay false. Vulkan only.
    pub skip_extensions: &'a [&'a CStr],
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
    /// validation, no cache or store, 262,144 image slots and 1,024 sampler slots.
    fn default() -> Self {
        Self {
            name: "orr",
            hooks: None,
            queues: QueueRequest::default(),
            diagnostics: Diagnostics::Off,
            validation: Validation::Environment,
            pipeline_cache: None,
            pipeline_store: None,
            compile_records: None,
            skip_extensions: &[],
            force_staging: false,
            #[cfg(feature = "nsight-perf")]
            perf_counters: None,
            image_heap_slots: 262_144,
            sampler_heap_slots: 1024,
            max_partitions: None,
            static_ray_linking: false,
            kernels: None,
        }
    }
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
    /// is false. Every
    /// pipeline compiles differently, so a device at this level takes a pipeline cache and
    /// store of its own: shared with the default level, each would keep replacing the other's.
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
    let mut files: Vec<_> = entries
        .flatten()
        .filter_map(|entry| {
            let meta = entry.metadata().ok()?;
            Some((meta.modified().ok()?, meta.len(), entry.path()))
        })
        .collect();
    files.sort();
    let cutoff = SystemTime::now().checked_sub(max_age);
    let mut total: u64 = files.iter().map(|(_, len, _)| len).sum();
    for (modified, len, path) in files {
        if total <= max_bytes && cutoff.is_none_or(|cutoff| modified >= cutoff) {
            break;
        }
        match std::fs::remove_file(&path) {
            Err(e) if e.kind() != ErrorKind::NotFound => {}
            _ => total -= len,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs::{self, File};

    use super::*;

    const DAY: Duration = Duration::from_secs(86_400);

    #[test]
    fn a_trim_removes_files_unused_for_the_age_then_the_oldest_past_the_size() {
        let dir = std::env::temp_dir().join(format!("orr-trim-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        // Name, days since last use, bytes.
        let files = [("a", 40, 1), ("b", 20, 10), ("c", 10, 10), ("d", 1, 10)];
        for (name, days, len) in files {
            let file = File::create(dir.join(name)).unwrap();
            file.set_len(len).unwrap();
            file.set_modified(SystemTime::now() - days * DAY).unwrap();
        }
        let left = || {
            let mut names: Vec<_> = fs::read_dir(&dir)
                .unwrap()
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        };

        trim_pipeline_store(&dir, 30 * DAY, 100).unwrap();
        assert_eq!(left(), ["b", "c", "d"]);
        trim_pipeline_store(&dir, 30 * DAY, 20).unwrap();
        assert_eq!(left(), ["c", "d"]);
        fs::remove_dir_all(&dir).unwrap();
    }
}
