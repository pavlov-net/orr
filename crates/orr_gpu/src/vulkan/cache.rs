//! The disk pipeline cache: one `VkPipelineCache` that every pipeline compiles through. The
//! file (`cache_file`) holds the device identity, the cache data and a checksum; a file from
//! another device, driver or format, or one the driver refuses or ignores, is rebuilt.
//! A device with a pipeline store (`store`) has no such cache.

use std::collections::HashSet;
use std::ffi::c_void;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use lye::vk;

use super::device::{Device, Shared};
use super::driver_cpu::DriverCpu;
use super::pipeline::StageParts;
use super::store::{From, PipelineStore};
use crate::cache_file::{Identity, decode, encode, mark_used, write};
use crate::{CompileCost, CompileRecord, Error, PipelineCacheReport, PipelineKind, RayShader};

/// The bytes `vkGetPipelineCacheData` would write for `cache`.
fn data_size(device: &lye::Device, cache: vk::PipelineCache) -> Option<usize> {
    let mut size = 0;
    // SAFETY: the cache is live, and a null data pointer asks only for the size.
    let queried = unsafe {
        (device.fp_v1_0().get_pipeline_cache_data)(
            device.handle(),
            cache,
            &raw mut size,
            std::ptr::null_mut(),
        )
    };
    (queried == vk::Result::SUCCESS).then_some(size)
}

/// Running out of memory says nothing about a cache file, which stays for the next run.
const OUT_OF_MEMORY: [vk::Result; 2] = [
    vk::Result::ERROR_OUT_OF_HOST_MEMORY,
    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
];

/// `data`, empty or from a file `decode` accepted, as a pipeline cache.
fn create_cache(device: &lye::Device, data: &[u8]) -> Result<vk::PipelineCache, vk::Result> {
    let info = vk::PipelineCacheCreateInfo::default().initial_data(data);
    // SAFETY: data that passed `decode` came from vkGetPipelineCacheData on this device and
    // driver; the driver checks its own header too.
    unsafe { device.create_pipeline_cache(&info, None) }
}

pub(super) struct PipelineCache {
    path: Option<PathBuf>,
    store: Option<PipelineStore>,
    identity: Identity,
    /// Null without a path or with a store, or when the driver could not create it.
    cache: vk::PipelineCache,
    /// The file held pipelines at open, or the store held files.
    loaded: bool,
    rejected: Option<String>,
    hits: AtomicU32,
    misses: AtomicU32,
    /// Held while saving; the misses counted when the file was last written.
    saved: Mutex<u32>,
    /// The keys of the pipelines being compiled now: a thread asking for one of them waits, then
    /// gets the pipeline from the driver's or this cache without compiling.
    compiling: Mutex<HashSet<blake3::Hash>>,
    compiled: Condvar,
}

/// A pipeline, whether the cache it came through held it, and what its creation took.
struct Created {
    pipeline: vk::Pipeline,
    hit: bool,
    wall: Duration,
    cpu: DriverCpu,
}

/// Marks a key as compiling until dropped.
struct CompileGuard<'a> {
    cache: &'a PipelineCache,
    key: blake3::Hash,
}

impl Drop for CompileGuard<'_> {
    fn drop(&mut self) {
        self.cache.compiling.lock().unwrap().remove(&self.key);
        self.cache.compiled.notify_all();
    }
}

impl PipelineCache {
    /// Opens the store in `store`, else the cache at `path`. A missing, damaged or foreign file
    /// starts the cache empty; so does one the driver refuses, which is removed, or ignores, which
    /// the next save replaces. The store needs `binary_fn`: without it nothing is stored.
    pub(super) fn open(
        device: &lye::Device,
        props: &vk::PhysicalDeviceProperties,
        path: Option<&Path>,
        store: Option<&Path>,
        binary_fn: Option<lye::khr::pipeline_binary::Device>,
    ) -> PipelineCache {
        let identity = Identity {
            vendor: props.vendor_id,
            device: props.device_id,
            driver_version: props.driver_version,
            cache_uuid: props.pipeline_cache_uuid,
        };
        let mut cache = PipelineCache {
            path: path.filter(|_| store.is_none()).map(Path::to_path_buf),
            store: None,
            identity,
            cache: vk::PipelineCache::null(),
            loaded: false,
            rejected: None,
            hits: AtomicU32::new(0),
            misses: AtomicU32::new(0),
            saved: Mutex::new(0),
            compiling: Mutex::default(),
            compiled: Condvar::new(),
        };
        if let Some(dir) = store {
            cache.store =
                binary_fn.and_then(|f| PipelineStore::open(dir, f, cache.identity.clone()));
            cache.loaded = cache.store.as_ref().is_some_and(PipelineStore::holds_files);
            log::info!(
                "pipeline store {}: {}",
                dir.display(),
                match (&cache.store, cache.loaded) {
                    (Some(_), true) => "pipelines read as they are asked for",
                    (Some(_), false) => "empty",
                    (None, _) => "unused, as the driver has no VK_KHR_pipeline_binary",
                }
            );
            return cache;
        }
        let Some(path) = path else { return cache };
        let file = match std::fs::read(path) {
            Ok(bytes) => Some(bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => {
                cache.rejected = Some(format!("unreadable: {e}"));
                None
            }
        };
        let initial = match file.as_deref().map(|f| decode(f, &cache.identity)) {
            Some(Ok(data)) => data,
            Some(Err(why)) => {
                cache.rejected = Some(why);
                &[]
            }
            None => &[],
        };
        let create = |data: &[u8]| create_cache(device, data);
        // A driver takes data it finds incompatible as an empty cache and reports success. The
        // cache is then no larger than a new one, and a file with pipelines in it is larger.
        let ignored = |pc: vk::PipelineCache| {
            let Ok(empty) = create(&[]) else {
                return false;
            };
            let sizes = (data_size(device, pc), data_size(device, empty));
            // SAFETY: the cache was never used.
            unsafe { device.destroy_pipeline_cache(empty, None) };
            matches!(sizes, (Some(size), Some(new)) if size <= new && initial.len() > new)
        };
        let created = create(initial);
        let unusable = match &created {
            Err(e) if !initial.is_empty() && !OUT_OF_MEMORY.contains(e) => {
                Some(format!("the driver refused it ({e:?})"))
            }
            Ok(pc) if !initial.is_empty() && ignored(*pc) => Some("the driver ignored it".into()),
            _ => None,
        };
        let created = match unusable {
            Some(why) => {
                log::warn!("pipeline cache {}: {why}", path.display());
                cache.rejected = Some(why);
                created.or_else(|_| {
                    let _ = std::fs::remove_file(path);
                    create(&[])
                })
            }
            None => {
                cache.loaded = created.is_ok() && !initial.is_empty();
                created
            }
        };
        match created {
            Ok(pc) => cache.cache = pc,
            Err(e) => log::warn!("pipeline cache: vkCreatePipelineCache failed ({e:?})"),
        }
        match &cache.rejected {
            Some(why) => log::info!("pipeline cache {}: file ignored ({why})", path.display()),
            None => log::info!(
                "pipeline cache {}: {} bytes loaded",
                path.display(),
                initial.len()
            ),
        }
        if cache.loaded {
            mark_used(path);
        }
        cache
    }

    /// Waits until no other thread is compiling `key`, then marks it as compiling.
    fn begin_compile(&self, key: blake3::Hash) -> CompileGuard<'_> {
        let compiling = self.compiling.lock().unwrap();
        self.compiled
            .wait_while(compiling, |compiling| compiling.contains(&key))
            .unwrap()
            .insert(key);
        CompileGuard { cache: self, key }
    }

    pub(super) fn destroy(&mut self, device: &lye::Device) {
        // SAFETY: no pipeline creation is running; the device is being destroyed. Null is
        // ignored.
        unsafe { device.destroy_pipeline_cache(self.cache, None) };
        self.cache = vk::PipelineCache::null();
    }
}

impl Shared {
    /// Creates a pipeline through the cache with `extra` creation flags, compiling it once when
    /// several threads ask for it. `stages` and `state`, whatever else the create info depends on,
    /// tell pipelines apart. `create` builds the create info with `next` as its `p_next` (creation
    /// flags, then creation feedback), calls the create function with `cache` and returns the
    /// driver CPU the call took. A ray tracing pipeline takes no executable statistics, which
    /// other pipelines capture where the device reports them; `shaders` reads a ray pipeline's
    /// shaders.
    /// Returns the pipeline and, where it compiled, what that cost and what the driver reports of
    /// the code it made, which is also logged. Every pipeline is recorded, one from a cache once.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn create_pipeline(
        &self,
        stages: &[&StageParts<'_>],
        state: &[u8],
        extra: vk::PipelineCreateFlags2,
        kind: PipelineKind,
        name: &str,
        call: &'static str,
        create: impl Fn(
            vk::PipelineCache,
            *const c_void,
        ) -> Result<(vk::Pipeline, DriverCpu), vk::Result>,
        shaders: impl FnOnce(vk::Pipeline) -> Vec<RayShader>,
    ) -> Result<(vk::Pipeline, Option<CompileCost>), Error> {
        let ray = kind == PipelineKind::Ray;
        let cache = &self.pipeline_cache;
        let cached_only = vk::PipelineCreateFlags2::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
        let compiles = !extra.contains(cached_only);
        // A request for cached pipelines only compiles nothing, so nothing waits for it. It needs
        // the key only to find in the store what a request that compiles wrote there.
        let key = (compiles || cache.store.is_some()).then(|| {
            let mut key = blake3::Hasher::new();
            for s in stages {
                s.key(&mut key);
            }
            key.update(state);
            let flags = self.pipeline_flags(!ray) | (extra & !cached_only);
            key.update(&flags.as_raw().to_le_bytes());
            if let Some(store) = &cache.store {
                key.update(store.global_key());
            }
            key.finalize()
        });
        let guard = {
            let _zone = crate::zone!("wait for the same compile");
            key.filter(|_| compiles).map(|k| cache.begin_compile(k))
        };
        let start = Instant::now();
        let attempt = |from: Option<From<'_>>| {
            let mut feedback = vk::PipelineCreationFeedback::default();
            let mut feedback_info = vk::PipelineCreationFeedbackCreateInfo::default()
                .pipeline_creation_feedback(&mut feedback);
            let mut flags = vk::PipelineCreateFlags2CreateInfo::default().flags(
                self.pipeline_flags(!ray)
                    | match from {
                        Some(From::Binaries(_)) => extra & !cached_only,
                        Some(From::Captured) => extra | vk::PipelineCreateFlags2::CAPTURE_DATA_KHR,
                        Some(From::DriverCache) | None => extra,
                    },
            );
            let mut binaries;
            if let Some(From::Binaries(b)) = from {
                binaries = b.info();
                binaries.p_next = std::ptr::from_mut(&mut feedback_info).cast();
                flags.p_next = std::ptr::from_ref(&binaries).cast();
            } else {
                flags.p_next = std::ptr::from_mut(&mut feedback_info).cast();
            }
            let called = Instant::now();
            let (pipeline, cpu) =
                create(cache.cache, std::ptr::from_ref(&flags).cast()).map_err(Error::vk(call))?;
            let wall = called.elapsed();
            // Drivers need not report a hit, and a creation that may not compile compiled nothing.
            let hit = !compiles
                || feedback
                    .flags
                    .contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT);
            Ok(Created {
                pipeline,
                hit,
                wall,
                cpu,
            })
        };
        let created = {
            let _zone = crate::zone!("compile in the driver");
            match (&cache.store, key) {
                (Some(store), Some(key)) => {
                    let (created, hit) = store.create(
                        key,
                        compiles,
                        |c: &Created| c.pipeline,
                        |f| attempt(Some(f)),
                    )?;
                    Created { hit, ..created }
                }
                _ => attempt(None)?,
            }
        };
        let raw = created.pipeline;
        if cache.cache != vk::PipelineCache::null() || cache.store.is_some() {
            // Counted after the pipeline is in the cache, so a save that sees the count sees
            // what it must write.
            let count = if created.hit {
                &cache.hits
            } else {
                &cache.misses
            };
            count.fetch_add(1, Ordering::Release);
        }
        drop(guard);
        let compiled = compiles && !created.hit;
        // Every pipeline is recorded, one from a cache too, so a run's limits hold on all the
        // pipelines it uses: the driver reports a cached pipeline's statistics and stacks as it
        // did when it compiled it.
        let recorded = key.filter(|&key| {
            self.compile_records.is_some()
                && (compiled || self.recorded_hits.lock().unwrap().insert(key))
        });
        let level = if compiled {
            log::Level::Info
        } else {
            log::Level::Debug
        };
        let shaders = if recorded.is_some() || log::log_enabled!(level) {
            shaders(raw)
        } else {
            Vec::new()
        };
        let cost = (compiled || recorded.is_some()).then(|| {
            let mut cost = CompileCost {
                stages: stages.len() as u32,
                instructions: stages.iter().map(|s| s.instructions()).sum(),
                entries: if ray {
                    Vec::new()
                } else {
                    stages.iter().map(|s| s.stage_entry()).collect()
                },
                code: if ray { None } else { self.code_statistics(raw) },
                shaders: shaders.clone(),
                ..CompileCost::default()
            };
            if compiled {
                cost.wall = created.wall;
                cost.cpu = created.cpu.serial + created.cpu.joined;
                cost.serial = created.cpu.serial;
                cost.longest_join = created.cpu.longest_join;
                cost.joins = created.cpu.joins;
            }
            cost
        });
        let compile = cost.clone().filter(|_| compiled);
        self.created(raw, name, start, compile.as_ref(), !ray, &shaders);
        if let (Some(key), Some(file), Some(cost)) = (recorded, &self.compile_records, cost) {
            let record = CompileRecord {
                kind,
                key: key.to_hex().to_string(),
                device: self.caps.device_name.replace(' ', "_"),
                driver: self.caps.driver.replace(' ', "_"),
                hit: !compiled,
                name: name.to_owned(),
                cost,
            };
            // One write per line, which a file opened to append adds whole, so the threads and
            // processes sharing the file need no lock.
            let mut file = file;
            let written = file.write_all(format!("{record}\n").as_bytes());
            if let Err(e) = written {
                log::warn!("compile records: {e}");
            }
        }
        Ok((raw, compile))
    }
}

impl Device {
    /// Writes the pipeline cache to the path given at device creation, replacing the file
    /// whole. Does nothing without a path, or when no pipeline has missed the cache since
    /// the device opened it or last wrote it. Safe to call from several threads and
    /// processes at once: each writes a whole file and the last one stays.
    pub fn save_pipeline_cache(&self) -> Result<(), Error> {
        let _zone = crate::zone!("save pipeline cache");
        let cache = &self.shared.pipeline_cache;
        let Some(path) = &cache.path else {
            return Ok(());
        };
        let mut saved = cache.saved.lock().unwrap();
        let misses = cache.misses.load(Ordering::Acquire);
        if misses == *saved {
            return Ok(());
        }
        // SAFETY: the cache is live (a miss was counted through it); VkPipelineCache is
        // internally synchronized.
        let data = unsafe { self.shared.device.get_pipeline_cache_data(cache.cache) }
            .map_err(Error::vk("vkGetPipelineCacheData"))?;
        let bytes = encode(&cache.identity, &data);
        write(path, &bytes)?;
        *saved = misses;
        log::debug!(
            "pipeline cache {}: saved {} bytes",
            path.display(),
            bytes.len()
        );
        Ok(())
    }

    /// How the pipeline cache file has served this device's pipelines so far.
    pub fn pipeline_cache_report(&self) -> PipelineCacheReport {
        let c = &self.shared.pipeline_cache;
        PipelineCacheReport {
            loaded: c.loaded,
            hits: c.hits.load(Ordering::Relaxed),
            misses: c.misses.load(Ordering::Relaxed),
            rejected: c.rejected.clone(),
        }
    }
}
