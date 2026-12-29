//! The pipelines of a session, each created once, and the pipeline store that keeps them between
//! sessions. A file of the store holds a [`Mark`], then a Metal 4 pipeline archive of one pipeline:
//! what a pipeline data set serializer recorded of its compile, which had the mark in the name of
//! its first function. A pipeline whose file Metal takes comes from the archive without compiling.
//!
//! Each file is asked only for the pipeline it was written for: asking an archive for an
//! intersection function it lacks that takes no constants makes the compile that follows fail
//! ("Failed to find compiled function in binary archives", macOS 27.2).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, PoisonError, RwLock};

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
use super::scratch::{FirstFunction, Mark, Scratch};
use super::store::Files;
use super::{Obj, lock};
use crate::compile::Creations;
use crate::{Error, PipelineReport};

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
/// the layer an archive it cannot unwrap, so a captured run compiles without the store. So does
/// one with `shader_validation`, whose archives Metal refuses to load.
pub(super) fn usable_path(
    path: Option<&Path>,
    capture: bool,
    shader_validation: bool,
) -> Option<&Path> {
    let path = path?;
    let why = if capture {
        "Metal's capture layer"
    } else if shader_validation {
        "Metal's shader validation"
    } else {
        return Some(path);
    };
    log::info!("pipeline store {}: not used under {why}", path.display());
    None
}

/// What decides whether a device can use an archive: the GPU, and the OS, whose Metal compiler
/// builds the binaries.
fn scope(device: &ProtocolObject<dyn MTLDevice>) -> String {
    let name = device.name();
    let os = NSProcessInfo::processInfo().operatingSystemVersionString();
    format!("orr Metal pipeline archive\0{name}\0{os}")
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
    pub(super) creations: Creations,
    /// This session's pipelines by key.
    computes: Mutex<HashMap<blake3::Hash, Obj<ComputeState>>>,
    renders: Mutex<HashMap<blake3::Hash, Obj<RenderState>>>,
    binaries: Mutex<HashMap<blake3::Hash, Obj<BinaryFunction>>>,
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
            store: dir.map(|dir| Files::open(dir, scope(device).as_bytes())),
            compiler: compiler.clone(),
            shader_validation,
            creations: Creations::default(),
            computes: Mutex::default(),
            renders: Mutex::default(),
            binaries: Mutex::default(),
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

    /// The pipeline of `key`: this session's, else from its file in the store, else compiled,
    /// which writes the file; refused with `cached_only` instead of compiling. `from_archive`
    /// takes it from an archive that holds it, and `compile` compiles it with the given compiler,
    /// both by `desc`, whose first function has the name the file's compile gave it.
    /// The second value says whether it came without compiling, which the caller counts
    /// ([`Creations::count`]) once it holds the whole pipeline: a ray tracing pipeline is one
    /// entry over its binary functions and launch kernels.
    fn get<T: Message>(
        &self,
        key: blake3::Hash,
        cached_only: bool,
        session: &Mutex<HashMap<blake3::Hash, Obj<T>>>,
        desc: &dyn FirstFunction,
        from_archive: impl Fn(&Archive) -> Result<Retained<T>, Retained<NSError>>,
        compile: impl FnOnce(&Compiler) -> Result<Retained<T>, Error>,
    ) -> Result<(Obj<T>, bool), Error> {
        let _guard = self.creations.begin(key);
        if let Some(p) = lock(session).get(&key) {
            return Ok((p.clone(), true));
        }
        let (raw, hit) = match &self.store {
            Some(files) => {
                let function = desc.first_function().expect("a pipeline's first function");
                let name = |mark: Mark| mark.name(desc, &function);
                files.get(
                    &key,
                    cached_only,
                    |payload| self.load(files, payload, name, &from_archive),
                    || self.record(files, name, compile),
                )?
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

    /// What `from_archive` takes from the archive `payload` holds, once `name` has named the
    /// function as its compile did.
    fn load<T: Message>(
        &self,
        files: &Files,
        payload: &[u8],
        name: impl Fn(Mark),
        from_archive: impl Fn(&Archive) -> Result<Retained<T>, Retained<NSError>>,
    ) -> Result<Retained<T>, String> {
        let (mark, archive) = payload
            .split_first_chunk::<{ Mark::LEN }>()
            .ok_or("no mark")?;
        name(Mark::from_bytes(*mark));
        // Metal opens archives from files only.
        let file = ArchiveFile::new(files.dir());
        std::fs::write(&file.0, archive).map_err(|e| e.to_string())?;
        let _turn = self.turn();
        let archive = self
            .device
            .newArchiveWithURL_error(&url(&file.0))
            .map_err(|e| described(&e))?;
        from_archive(&archive).map_err(|e| described(&e))
    }

    /// What `compile` compiles, and the payload of its file: the mark `name` put in the
    /// function's name, then the archive. `None` for the payload when Metal gives no archive.
    fn record<T: Message>(
        &self,
        files: &Files,
        name: impl Fn(Mark),
        compile: impl FnOnce(&Compiler) -> Result<Retained<T>, Error>,
    ) -> Result<(Retained<T>, Option<Vec<u8>>), Error> {
        let mark = Mark::new();
        name(mark);
        // Declared first to be dropped last.
        let _scratch = Scratch::new(mark);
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
        let payload = serializer
            .serializeAsArchiveAndFlushToURL_error(&url(&file.0))
            .map_err(|e| described(&e))
            .and_then(|()| std::fs::read(&file.0).map_err(|e| e.to_string()))
            .inspect_err(|e| log::warn!("pipeline store: Metal gave no archive ({e})"))
            .ok()
            .map(|archive| [mark.as_bytes(), &archive[..]].concat());
        Ok((made, payload))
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
            &**desc,
            |archive| archive.newComputePipelineStateWithDescriptor_error(desc),
            |compiler| super::pipeline::compile_compute(compiler, desc, name),
        )?;
        c.creations.count(hit);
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
            &**desc,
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
            &**desc,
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
        desc: &dyn FirstFunction,
        from_archive: impl Fn(&Archive) -> Result<Retained<RenderState>, Retained<NSError>>,
        compile: impl FnOnce(&Compiler) -> Result<Retained<RenderState>, Error>,
    ) -> Result<Obj<RenderState>, Error> {
        let c = &self.pipeline_cache;
        let (p, hit) = c.get(key, cached_only, &c.renders, desc, from_archive, compile)?;
        c.creations.count(hit);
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
    /// How many of this device's pipelines compiled so far, and how many didn't need to.
    pub fn pipeline_report(&self) -> PipelineReport {
        self.shared.pipeline_cache.creations.report()
    }
}
