//! The pipelines of a session, each created once, and the pipeline store that keeps them between
//! sessions. A file of the store holds a Metal 4 pipeline archive of one pipeline: what a
//! pipeline data set serializer recorded of its compile. A pipeline whose file Metal takes comes
//! from the archive without compiling.
//!
//! Each file is asked only for the pipeline it was written for: asking an archive for an
//! intersection function it lacks that takes no constants makes the compile that follows fail
//! ("Failed to find compiled function in binary archives", macOS 27.2).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, PoisonError, RwLock};

use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_foundation::{NSError, NSProcessInfo, NSString, NSURL};
use objc2_metal::{
    MTL4Archive, MTL4BinaryFunction, MTL4BinaryFunctionDescriptor, MTL4Compiler,
    MTL4CompilerDescriptor, MTL4ComputePipelineDescriptor, MTL4PipelineDataSetSerializer,
    MTL4PipelineDataSetSerializerConfiguration, MTL4PipelineDataSetSerializerDescriptor,
    MTL4PipelineStageDynamicLinkingDescriptor, MTLCaptureManager, MTLComputePipelineState,
    MTLDevice, MTLRenderPipelineState,
};

use super::device::{Device, Shared, metal_error};
use super::{Obj, lock};
use crate::store::Files;
use crate::{Error, PipelineStoreReport};

type Archive = ProtocolObject<dyn MTL4Archive>;
type Serializer = ProtocolObject<dyn MTL4PipelineDataSetSerializer>;
pub(super) type Compiler = ProtocolObject<dyn MTL4Compiler>;
type ComputeState = ProtocolObject<dyn MTLComputePipelineState>;
type RenderState = ProtocolObject<dyn MTLRenderPipelineState>;
pub(super) type BinaryFunction = ProtocolObject<dyn MTL4BinaryFunction>;

/// Metal's capture layer is loaded (`MTL_CAPTURE_ENABLED=1`, or a run under Xcode's
/// debugger): it wraps the device's objects in its own.
pub(super) fn capture_layer() -> bool {
    // SAFETY: a class method without arguments, safe from any thread.
    let manager = unsafe { MTLCaptureManager::sharedCaptureManager() };
    AnyObject::class(&manager)
        .name()
        .to_bytes()
        .starts_with(b"Capture")
}

/// `path`, unless `capture` says Metal's capture layer is loaded. Under it a compile given an
/// archive to look binaries up in faults or never returns inside the driver's conversion of
/// that archive (`convertBinaryArchives`, macOS 27.2), and a compiler with a serializer hands
/// the layer an archive it cannot unwrap, so a captured run compiles without the store.
pub(super) fn usable_path(path: Option<&Path>, capture: bool) -> Option<&Path> {
    let path = path?;
    if capture {
        log::info!(
            "pipeline store {}: not used under Metal's capture layer",
            path.display()
        );
        return None;
    }
    Some(path)
}

/// What decides whether a device can use an archive: the GPU, the OS, whose Metal compiler builds
/// the binaries, and whether that adds shader validation to them.
fn scope(device: &ProtocolObject<dyn MTLDevice>, shader_validation: bool) -> String {
    let name = device.name();
    let os = NSProcessInfo::processInfo().operatingSystemVersionString();
    format!("orr Metal pipeline archive\0{name}\0{os}\0{shader_validation}")
}

fn url(path: &Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()))
}

/// A file beside the store's that Metal reads or writes an archive in, removed when dropped.
struct ArchiveFile(PathBuf);

impl ArchiveFile {
    /// A name no other thread or process uses.
    fn new(dir: &Path) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        Self(dir.join(format!("{}.{n}.mtl4archive", std::process::id())))
    }
}

impl Drop for ArchiveFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn described(e: &NSError) -> String {
    e.localizedDescription().to_string()
}

pub(super) struct PipelineCache {
    device: Obj<ProtocolObject<dyn MTLDevice>>,
    store: Option<Files>,
    /// Compiles what no store keeps.
    compiler: Obj<Compiler>,
    /// Metal validates shaders, so lookups and compiles run one at a time ([`PipelineCache::turn`]).
    shader_validation: bool,
    hits: AtomicU32,
    misses: AtomicU32,
    /// This session's pipelines by key.
    computes: Mutex<HashMap<blake3::Hash, Obj<ComputeState>>>,
    renders: Mutex<HashMap<blake3::Hash, Obj<RenderState>>>,
    binaries: Mutex<HashMap<blake3::Hash, Obj<BinaryFunction>>>,
    /// The keys of the pipelines being created now: a thread asking for one of them waits,
    /// then finds it among this session's.
    compiling: Mutex<HashSet<blake3::Hash>>,
    compiled: Condvar,
}

/// Marks a key as being created until dropped.
struct CompileGuard<'a> {
    cache: &'a PipelineCache,
    key: blake3::Hash,
}

impl Drop for CompileGuard<'_> {
    fn drop(&mut self) {
        lock(&self.cache.compiling).remove(&self.key);
        self.cache.compiled.notify_all();
    }
}

/// A compiler, which records what it compiles in `serializer`.
pub(super) fn new_compiler(
    device: &ProtocolObject<dyn MTLDevice>,
    serializer: Option<&Serializer>,
) -> Result<Obj<Compiler>, Error> {
    let desc = MTL4CompilerDescriptor::new();
    desc.setPipelineDataSetSerializer(serializer);
    device
        .newCompilerWithDescriptor_error(&desc)
        .map(Obj)
        .map_err(|e| metal_error("newCompilerWithDescriptor", &e))
}

impl PipelineCache {
    /// With the store in `dir`. `compiler` compiles where there is none. `shader_validation` says
    /// whether Metal validates shaders.
    pub(super) fn open(
        device: &Obj<ProtocolObject<dyn MTLDevice>>,
        compiler: &Obj<Compiler>,
        dir: Option<&Path>,
        shader_validation: bool,
    ) -> PipelineCache {
        PipelineCache {
            device: device.clone(),
            store: dir.map(|dir| Files::open(dir, scope(device, shader_validation).as_bytes())),
            compiler: compiler.clone(),
            shader_validation,
            hits: AtomicU32::new(0),
            misses: AtomicU32::new(0),
            computes: Mutex::default(),
            renders: Mutex::default(),
            binaries: Mutex::default(),
            compiling: Mutex::default(),
            compiled: Condvar::new(),
        }
    }

    /// Held until dropped while a function is looked up or anything compiles. Under shader
    /// validation it keeps out every other thread, of any device: there both change the
    /// relocations of a function object that everything in the process using the function shares.
    /// Metal takes no lock for that, so two threads at once can free the same memory. Without
    /// validation the relocations never change, so it keeps out only devices that validate, and
    /// compiles run in parallel.
    pub(super) fn turn(&self) -> impl Sized + use<> {
        static TURNS: RwLock<()> = RwLock::new(());
        let alone = self.shader_validation;
        (
            alone.then(|| TURNS.write().unwrap_or_else(PoisonError::into_inner)),
            (!alone).then(|| TURNS.read().unwrap_or_else(PoisonError::into_inner)),
        )
    }

    /// Waits until no other thread is creating `key`, then marks it as being created.
    fn begin_compile(&self, key: blake3::Hash) -> CompileGuard<'_> {
        let compiling = lock(&self.compiling);
        self.compiled
            .wait_while(compiling, |c| c.contains(&key))
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key);
        CompileGuard { cache: self, key }
    }

    /// The pipeline of `key`: this session's, else from its file in the store, else compiled,
    /// which writes the file; refused with `cached_only` instead of compiling. `from_archive`
    /// takes it from an archive that holds it, and `compile` compiles it with the given compiler.
    /// The second value says whether it came without compiling, which the caller counts
    /// ([`PipelineCache::count`]) once it holds the whole pipeline: a ray tracing pipeline is one
    /// entry over its binary functions and launch kernels.
    fn get<T: Message>(
        &self,
        key: blake3::Hash,
        cached_only: bool,
        session: &Mutex<HashMap<blake3::Hash, Obj<T>>>,
        from_archive: impl Fn(&Archive) -> Result<Retained<T>, Retained<NSError>>,
        compile: impl FnOnce(&Compiler) -> Result<Retained<T>, Error>,
    ) -> Result<(Obj<T>, bool), Error> {
        let _guard = self.begin_compile(key);
        if let Some(p) = lock(session).get(&key) {
            return Ok((p.clone(), true));
        }
        let (raw, hit) = match &self.store {
            Some(files) => {
                let name = files.name(&key);
                let load = |payload: &[u8]| self.load(files, payload, &from_archive);
                match files.load(&name, load) {
                    Some(p) => (p, true),
                    None if cached_only => return Err(Error::CompileRequired),
                    None => files.compile(&name, load, || self.record(files, compile))?,
                }
            }
            None if cached_only => return Err(Error::CompileRequired),
            None => {
                let _turn = self.turn();
                (compile(&self.compiler)?, false)
            }
        };
        let raw = Obj(raw);
        lock(session).insert(key, raw.clone());
        Ok((raw, hit))
    }

    /// What `from_archive` takes from the archive `payload` holds.
    fn load<T: Message>(
        &self,
        files: &Files,
        payload: &[u8],
        from_archive: impl Fn(&Archive) -> Result<Retained<T>, Retained<NSError>>,
    ) -> Result<Retained<T>, String> {
        // Metal opens archives from files only.
        let file = ArchiveFile::new(files.dir());
        std::fs::write(&file.0, payload).map_err(|e| e.to_string())?;
        let _turn = self.turn();
        let archive = self
            .device
            .newArchiveWithURL_error(&url(&file.0))
            .map_err(|e| described(&e))?;
        from_archive(&archive).map_err(|e| described(&e))
    }

    /// What `compile` compiles, and the archive of it for its file; `None` for the archive when
    /// Metal gives none.
    fn record<T: Message>(
        &self,
        files: &Files,
        compile: impl FnOnce(&Compiler) -> Result<Retained<T>, Error>,
    ) -> Result<(Retained<T>, Option<Vec<u8>>), Error> {
        let desc = MTL4PipelineDataSetSerializerDescriptor::new();
        // Binaries alone: with descriptors captured too, serializing an archive fails
        // without an error (macOS 27.0.1).
        desc.setConfiguration(MTL4PipelineDataSetSerializerConfiguration::CaptureBinaries);
        // One of each per pipeline, as an archive takes all its serializer recorded, and
        // serializing during a compile that records crashes Metal.
        let serializer = self
            .device
            .newPipelineDataSetSerializerWithDescriptor(&desc);
        let compiler = new_compiler(&self.device, Some(&serializer))?;
        let _turn = self.turn();
        let made = compile(&compiler)?;
        let file = ArchiveFile::new(files.dir());
        let archive = serializer
            .serializeAsArchiveAndFlushToURL_error(&url(&file.0))
            .map_err(|e| described(&e))
            .and_then(|()| std::fs::read(&file.0).map_err(|e| e.to_string()))
            .inspect_err(|e| log::warn!("pipeline store: Metal gave no archive ({e})"))
            .ok();
        Ok((made, archive))
    }

    /// Counts a pipeline as a hit or a miss.
    pub(super) fn count(&self, hit: bool) {
        if self.store.is_some() {
            if hit { &self.hits } else { &self.misses }.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl Shared {
    /// The compute pipeline of `key` through the cache, named `name` in errors.
    pub(super) fn cached_compute(
        &self,
        key: blake3::Hash,
        cached_only: bool,
        desc: &Retained<MTL4ComputePipelineDescriptor>,
        name: &str,
    ) -> Result<Obj<ComputeState>, Error> {
        let c = &self.pipeline_cache;
        let (p, hit) = c.get(
            key,
            cached_only,
            &c.computes,
            |archive| archive.newComputePipelineStateWithDescriptor_error(desc),
            |compiler| super::pipeline::compile_compute(compiler, desc, name),
        )?;
        c.count(hit);
        Ok(p)
    }

    /// The launch kernel of `key` with the call stack depth and binary functions of `linking`,
    /// through the cache, as [`Shared::cached_compute`], and whether it was a hit: a part of a
    /// ray tracing pipeline, which its creation counts.
    pub(super) fn cached_linked_compute(
        &self,
        key: blake3::Hash,
        cached_only: bool,
        desc: &Retained<MTL4ComputePipelineDescriptor>,
        linking: &Retained<MTL4PipelineStageDynamicLinkingDescriptor>,
        name: &str,
    ) -> Result<(Obj<ComputeState>, bool), Error> {
        let c = &self.pipeline_cache;
        c.get(
            key,
            cached_only,
            &c.computes,
            |archive| {
                archive.newComputePipelineStateWithDescriptor_dynamicLinkingDescriptor_error(
                    desc, linking,
                )
            },
            |compiler| {
                compiler
                    .newComputePipelineStateWithDescriptor_dynamicLinkingDescriptor_compilerTaskOptions_error(
                        desc,
                        Some(linking),
                        None,
                    )
                    .map_err(|e| named(metal_error("newComputePipelineState", &e), name))
            },
        )
    }

    /// The binary function `desc` describes, through the cache as a pipeline is, and whether it
    /// was a hit: a part of a ray tracing pipeline, as [`Shared::cached_linked_compute`].
    pub(super) fn cached_binary(
        &self,
        key: blake3::Hash,
        cached_only: bool,
        desc: &Retained<MTL4BinaryFunctionDescriptor>,
        name: &str,
    ) -> Result<(Obj<BinaryFunction>, bool), Error> {
        let c = &self.pipeline_cache;
        c.get(
            key,
            cached_only,
            &c.binaries,
            |archive| archive.newBinaryFunctionWithDescriptor_error(desc),
            |compiler| {
                compiler
                    .newBinaryFunctionWithDescriptor_compilerTaskOptions_error(desc, None)
                    .map_err(|e| named(metal_error("newBinaryFunction", &e), name))
            },
        )
    }

    /// The render pipeline of `key` through the cache, as [`Shared::cached_compute`].
    pub(super) fn cached_render(
        &self,
        key: blake3::Hash,
        cached_only: bool,
        from_archive: impl Fn(&Archive) -> Result<Retained<RenderState>, Retained<NSError>>,
        compile: impl FnOnce(&Compiler) -> Result<Retained<RenderState>, Error>,
    ) -> Result<Obj<RenderState>, Error> {
        let c = &self.pipeline_cache;
        let (p, hit) = c.get(key, cached_only, &c.renders, from_archive, compile)?;
        c.count(hit);
        Ok(p)
    }
}

/// `e` with `name` before its message.
pub(super) fn named(mut e: Error, name: &str) -> Error {
    if let Error::Metal { message, .. } = &mut e {
        *message = format!("{name}: {message}");
    }
    e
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
