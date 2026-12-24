//! Pipeline creation: through the pipeline store (`store`) where the device has one, and once
//! when several threads ask for one pipeline.

use std::cell::Cell;
use std::collections::HashSet;
use std::ffi::c_void;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use lye::vk;

use super::device::{Device, Shared};
use super::driver_cpu::DriverCpu;
use super::pipeline::StageParts;
use super::store::{From, PipelineStore};
use crate::{CompileCost, CompileRecord, Error, PipelineKind, PipelineStoreReport, RayShader};

pub(super) struct PipelineCache {
    store: Option<PipelineStore>,
    hits: AtomicU32,
    misses: AtomicU32,
    /// The keys of the pipelines being compiled now: a thread asking for one of them waits, then
    /// gets the pipeline from the store or the driver's cache without compiling.
    compiling: Mutex<HashSet<blake3::Hash>>,
    compiled: Condvar,
}

/// A pipeline, whether it came without compiling, and what its creation took.
struct Created {
    pipeline: vk::Pipeline,
    hit: bool,
    wall: Duration,
    cpu: DriverCpu,
}

/// What a pipeline's create info is built for: its creation, or the driver's key of it.
pub(super) struct Call<'a> {
    /// The create info's `p_next`: the creation flags.
    pub(super) next: *const c_void,
    /// Takes the finished create info in place of the creation.
    describe: Option<&'a dyn Fn(*const c_void)>,
}

impl Call<'_> {
    /// What `create` returns, which creates the pipeline from `info`. For the driver's key it isn't
    /// called, and the pipeline is null.
    pub(super) fn run<I>(
        &self,
        info: &I,
        create: impl FnOnce() -> Result<(vk::Pipeline, DriverCpu), vk::Result>,
    ) -> Result<(vk::Pipeline, DriverCpu), vk::Result> {
        let Some(describe) = self.describe else {
            return create();
        };
        describe(std::ptr::from_ref(info).cast());
        Ok((vk::Pipeline::null(), DriverCpu::default()))
    }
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
    /// With the store in `dir`, which needs `binary_fn`: without it nothing is stored.
    pub(super) fn open(
        props: &vk::PhysicalDeviceProperties,
        dir: Option<&Path>,
        full_validation: bool,
        binary_fn: Option<lye::khr::pipeline_binary::Device>,
    ) -> PipelineCache {
        let store = dir.and_then(|dir| {
            if binary_fn.is_none() {
                log::info!(
                    "pipeline store {}: unused, as the driver has no VK_KHR_pipeline_binary",
                    dir.display()
                );
            }
            PipelineStore::open(dir, props, full_validation, binary_fn?)
        });
        PipelineCache {
            store,
            hits: AtomicU32::new(0),
            misses: AtomicU32::new(0),
            compiling: Mutex::default(),
            compiled: Condvar::new(),
        }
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
}

impl Shared {
    /// Creates a pipeline through the store with `extra` creation flags, compiling it once when
    /// several threads ask for it. `stages` and `state`, whatever else the create info depends on,
    /// tell pipelines apart. In the store the driver's key of the create info does too, so that a
    /// change to how orr fills it in doesn't find the pipelines from before. `create` builds the
    /// create info with [`Call::next`] and has [`Call::run`] call the create function, which returns
    /// the driver CPU the call took. A ray tracing pipeline takes no executable statistics, which
    /// other pipelines capture where the device reports them; `shaders` reads a ray pipeline's
    /// shaders.
    ///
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
        create: impl Fn(&Call<'_>) -> Result<(vk::Pipeline, DriverCpu), vk::Result>,
        shaders: impl FnOnce(vk::Pipeline) -> Vec<RayShader>,
    ) -> Result<(vk::Pipeline, Option<CompileCost>), Error> {
        let ray = kind == PipelineKind::Ray;
        let cache = &self.pipeline_cache;
        let cached_only = vk::PipelineCreateFlags2::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
        let compiles = !extra.contains(cached_only);
        // A request for cached pipelines only compiles nothing, so nothing waits for it. It needs
        // the key only to find in the store what a request that compiles wrote there.
        let key = if compiles || cache.store.is_some() {
            let mut key = blake3::Hasher::new();
            for s in stages {
                s.key(&mut key);
            }
            key.update(state);
            let flags = self.pipeline_flags(!ray) | (extra & !cached_only);
            key.update(&flags.as_raw().to_le_bytes());
            if let Some(store) = &cache.store {
                let _zone = crate::zone!("the driver's key");
                let flags = vk::PipelineCreateFlags2CreateInfo::default().flags(flags);
                let driver = Cell::new(None);
                create(&Call {
                    next: std::ptr::from_ref(&flags).cast(),
                    // SAFETY: `create` finished this create info, of a pipeline of the device.
                    describe: Some(&|info| driver.set(Some(unsafe { store.driver_key(info) }))),
                })
                .map_err(Error::vk(call))?;
                key.update(&driver.take().expect("`create` runs its call")?);
            }
            let key = key.finalize();
            Some(cache.store.as_ref().map_or(key, |store| store.name(&key)))
        } else {
            None
        };
        let guard = {
            let _zone = crate::zone!("wait for the same compile");
            key.filter(|_| compiles).map(|k| cache.begin_compile(k))
        };
        let start = Instant::now();
        let attempt = |from: Option<From<'_>>| {
            let mut flags = vk::PipelineCreateFlags2CreateInfo::default().flags(
                self.pipeline_flags(!ray)
                    | match from {
                        Some(From::Binaries(_)) => extra & !cached_only,
                        Some(From::Captured) => extra | vk::PipelineCreateFlags2::CAPTURE_DATA_KHR,
                        Some(From::DriverCache) | None => extra,
                    },
            );
            let binaries;
            if let Some(From::Binaries(b)) = from {
                binaries = b.info();
                flags.p_next = std::ptr::from_ref(&binaries).cast();
            }
            let called = Instant::now();
            let (pipeline, cpu) = create(&Call {
                next: std::ptr::from_ref(&flags).cast(),
                describe: None,
            })
            .map_err(Error::vk(call))?;
            Ok(Created {
                pipeline,
                // A creation that may not compile compiled nothing.
                hit: !compiles,
                wall: called.elapsed(),
                cpu,
            })
        };
        let created = {
            let _zone = crate::zone!("compile in the driver");
            match (&cache.store, key) {
                (Some(store), Some(key)) => {
                    let (created, hit) = store.create(
                        &key,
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
        if cache.store.is_some() {
            let count = if created.hit {
                &cache.hits
            } else {
                &cache.misses
            };
            count.fetch_add(1, Ordering::Relaxed);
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
    /// How the pipeline store has served this device's pipelines so far.
    pub fn pipeline_store_report(&self) -> PipelineStoreReport {
        let c = &self.shared.pipeline_cache;
        PipelineStoreReport {
            hits: c.hits.load(Ordering::Relaxed),
            misses: c.misses.load(Ordering::Relaxed),
        }
    }
}
