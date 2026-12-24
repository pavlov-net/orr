//! Pipeline creation. The driver keeps what it compiled, in the process and on disk, so each
//! pipeline is asked for from its cache first and compiled where that lacks it, once when several
//! threads ask for one pipeline.

use std::collections::HashSet;
use std::ffi::c_void;
use std::io::Write;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use lye::vk;

use super::device::{Device, Shared};
use super::driver_cpu::DriverCpu;
use super::pipeline::StageParts;
use crate::{CompileCost, CompileRecord, Error, PipelineKind, PipelineReport, RayShader};

#[derive(Default)]
pub(super) struct PipelineCache {
    hits: AtomicU32,
    misses: AtomicU32,
    /// The keys of the pipelines being created now: a thread asking for one of them waits, then
    /// gets the pipeline from the driver's cache without compiling.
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
    /// Creates a pipeline with `extra` creation flags, compiling it once when several threads ask
    /// for it. `stages` and `state`, whatever else the create info depends on, tell pipelines
    /// apart. `create` calls the create function with the creation flags it is given in the create
    /// info's `p_next` chain, and returns the driver CPU the call took. A ray tracing pipeline
    /// takes no executable statistics, which other pipelines capture where the device reports
    /// them; `shaders` reads a ray pipeline's shaders.
    ///
    /// Returns the pipeline and, where it compiled, what that cost and what the driver reports of
    /// the code it made, which is also logged. Every pipeline is recorded, one from the driver's
    /// cache once.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn create_pipeline(
        &self,
        stages: &[&StageParts<'_>],
        state: &[u8],
        extra: vk::PipelineCreateFlags2,
        kind: PipelineKind,
        name: &str,
        call: &'static str,
        create: impl Fn(*const c_void) -> Result<(vk::Pipeline, DriverCpu), vk::Result>,
        shaders: impl FnOnce(vk::Pipeline) -> Vec<RayShader>,
    ) -> Result<(vk::Pipeline, Option<CompileCost>), Error> {
        let ray = kind == PipelineKind::Ray;
        let cache = &self.pipeline_cache;
        let cached_only = vk::PipelineCreateFlags2::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
        let compiles = !extra.contains(cached_only);
        let flags = self.pipeline_flags(!ray) | (extra & !cached_only);
        // A request for cached pipelines only compiles nothing, so nothing waits for it.
        let key = (compiles || self.compile_records.is_some()).then(|| {
            let mut key = blake3::Hasher::new();
            for s in stages {
                s.key(&mut key);
            }
            key.update(state);
            key.update(&flags.as_raw().to_le_bytes());
            key.finalize()
        });
        let guard = {
            let _zone = crate::zone!("wait for the same compile");
            key.filter(|_| compiles).map(|k| cache.begin_compile(k))
        };
        let start = Instant::now();
        let attempt = |flags, hit| {
            let flags = vk::PipelineCreateFlags2CreateInfo::default().flags(flags);
            let called = Instant::now();
            let (pipeline, cpu) =
                create(std::ptr::from_ref(&flags).cast()).map_err(Error::vk(call))?;
            Ok(Created {
                pipeline,
                hit,
                wall: called.elapsed(),
                cpu,
            })
        };
        let cached = {
            let _zone = crate::zone!("look in the driver's cache");
            attempt(flags | cached_only, true)
        };
        let created = match cached {
            Err(Error::CompileRequired) if compiles => {
                let _zone = crate::zone!("compile in the driver");
                attempt(flags, false)?
            }
            cached => cached?,
        };
        let raw = created.pipeline;
        let count = if created.hit {
            &cache.hits
        } else {
            &cache.misses
        };
        count.fetch_add(1, Ordering::Relaxed);
        drop(guard);
        let compiled = !created.hit;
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
    /// How many of this device's pipelines compiled so far, and how many didn't need to.
    pub fn pipeline_report(&self) -> PipelineReport {
        let c = &self.shared.pipeline_cache;
        PipelineReport {
            hits: c.hits.load(Ordering::Relaxed),
            misses: c.misses.load(Ordering::Relaxed),
        }
    }
}
