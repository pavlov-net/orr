//! The disk pipeline cache over Metal 4 pipeline archives. The cache's compiler records every
//! pipeline it compiles in a pipeline data set serializer; saving writes those as an archive into
//! the same file the Vulkan backend writes (`cache_file`). Its payload starts with the archive's
//! own header, as Vulkan's starts with the driver's. Loading checks both, writes the archive
//! beside the cache file for Metal to open, and looks pipelines up in it: a pipeline the archive
//! holds is a hit. Hits compile with the archive to look binaries up in, so the serializer
//! records them too and a save keeps them.
//!
//! Serializing empties the serializer, so a save first compiles again, from the last saved
//! archive, the pipelines an earlier save took out of it. A saved file holds the pipelines this
//! session created, not ones the loaded archive held that it never asked for.
//!
//! The payload lists the keys of the pipelines its archive holds, after the header, and only
//! those are looked up in it: asking an archive for an intersection function it lacks that takes
//! no constants makes the compile that follows fail ("Failed to find compiled function in binary
//! archives", macOS 27.2).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, PoisonError, RwLock};

use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_foundation::{NSArray, NSProcessInfo, NSString, NSURL};
use objc2_metal::{
    MTL4Archive, MTL4BinaryFunction, MTL4BinaryFunctionDescriptor, MTL4Compiler,
    MTL4CompilerDescriptor, MTL4CompilerTaskOptions, MTL4ComputePipelineDescriptor,
    MTL4PipelineDataSetSerializer, MTL4PipelineDataSetSerializerConfiguration,
    MTL4PipelineDataSetSerializerDescriptor, MTL4PipelineDescriptor,
    MTL4PipelineStageDynamicLinkingDescriptor, MTLCaptureManager, MTLComputePipelineState,
    MTLDevice, MTLRenderPipelineState,
};

use super::device::{Device, Shared, metal_error};
use super::{Obj, lock};
use crate::cache_file::{Identity, decode, encode, mark_used, write};
use crate::{Error, PipelineCacheReport};

/// Apple's PCI vendor ID.
const APPLE: u32 = 0x106b;
/// The archive header: its size, version, vendor, device and the cache UUID, laid out as
/// Vulkan's `VkPipelineCacheHeaderVersionOne`.
const ARCHIVE_HEADER: usize = 32;
const ARCHIVE_VERSION: u32 = 2;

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
/// the layer an archive it cannot unwrap, so a captured run compiles without the cache.
pub(super) fn usable_path(path: Option<&Path>, capture: bool) -> Option<&Path> {
    let path = path?;
    if capture {
        log::info!(
            "pipeline cache {}: not used under Metal's capture layer",
            path.display()
        );
        return None;
    }
    Some(path)
}

fn word(hash: &blake3::Hash) -> u32 {
    u32::from_le_bytes(*hash.as_bytes().first_chunk().unwrap())
}

/// The device's identity: the GPU by name, and the OS, whose Metal compiler builds the binaries.
fn identity(device: &ProtocolObject<dyn MTLDevice>) -> Identity {
    let name = device.name().to_string();
    let os = NSProcessInfo::processInfo()
        .operatingSystemVersionString()
        .to_string();
    let uuid = blake3::hash(format!("orr Metal pipeline archive\0{name}\0{os}").as_bytes());
    Identity {
        vendor: APPLE,
        device: word(&blake3::hash(name.as_bytes())),
        driver_version: word(&blake3::hash(os.as_bytes())),
        cache_uuid: *uuid.as_bytes().first_chunk().unwrap(),
    }
}

/// The archive header for `id`.
fn archive_header(id: &Identity) -> [u8; ARCHIVE_HEADER] {
    let mut h = [0; ARCHIVE_HEADER];
    for (i, v) in [ARCHIVE_HEADER as u32, ARCHIVE_VERSION, id.vendor, id.device]
        .into_iter()
        .enumerate()
    {
        h[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    h[16..].copy_from_slice(&id.cache_uuid);
    h
}

fn url(path: &Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()))
}

/// `path` with `.{pid}.{what}` appended: a file of this process beside it.
fn beside(path: &Path, what: &str) -> PathBuf {
    let mut p = path.as_os_str().to_owned();
    p.push(format!(".{}.{what}", std::process::id()));
    PathBuf::from(p)
}

/// A pipeline this session created, to compile again when a save has emptied the serializer.
/// The descriptors are not changed once made.
pub(super) enum Record {
    Compute(Obj<MTL4ComputePipelineDescriptor>),
    /// A launch kernel of a ray tracing pipeline, with its call stack depth and any binary
    /// functions it links.
    Linked(
        Obj<MTL4ComputePipelineDescriptor>,
        Obj<MTL4PipelineStageDynamicLinkingDescriptor>,
    ),
    Render(Obj<MTL4PipelineDescriptor>),
    Binary(Obj<MTL4BinaryFunctionDescriptor>),
}

/// A record and its cache key; `held` while the serializer holds what it describes, which a
/// save then writes.
struct Entry {
    key: blake3::Hash,
    record: Record,
    held: bool,
}

/// An archive pipelines are looked up in, the file Metal reads it from and the keys of the
/// pipelines it holds.
struct Held {
    archive: Obj<Archive>,
    file: PathBuf,
    keys: HashSet<blake3::Hash>,
}

/// The keys an archive's payload lists after its header, and the archive's bytes after them;
/// none when the list is cut short.
fn split_keys(payload: &[u8]) -> Option<(HashSet<blake3::Hash>, &[u8])> {
    let (count, rest) = payload.split_first_chunk::<4>()?;
    let count = u32::from_le_bytes(*count) as usize;
    let list = rest.get(..count.checked_mul(32)?)?;
    let keys = list
        .as_chunks::<32>()
        .0
        .iter()
        .map(|k| blake3::Hash::from_bytes(*k))
        .collect();
    Some((keys, &rest[list.len()..]))
}

/// What the saves so far did.
#[derive(Default)]
struct Saved {
    /// The misses the last one that wrote the file counted.
    misses: u32,
    /// How many records the last one, written or not, took out of the serializer.
    flushed: usize,
    /// How many archives this session has saved, which names their files.
    archives: u32,
}

pub(super) struct PipelineCache {
    path: Option<PathBuf>,
    identity: Identity,
    /// The archive pipelines are looked up in, the loaded or last saved one.
    archive: Mutex<Option<Held>>,
    /// This session's pipelines in creation order; with a path only.
    records: Mutex<Vec<Entry>>,
    /// Held to read by pipeline creation, so a save, which holds it to write, sees every
    /// pipeline the serializer recorded among the records, and empties the serializer under no
    /// compile, which crashes Metal.
    saving: RwLock<()>,
    /// Compiles what the cache holds, with `saving` held. [`PipelineCache::get`] lends it to
    /// its callers.
    compiler: Obj<Compiler>,
    /// Records what `compiler` compiles; with a path only.
    serializer: Option<Obj<Serializer>>,
    /// Metal validates shaders, so lookups and compiles run one at a time ([`PipelineCache::turn`]).
    shader_validation: bool,
    loaded: bool,
    rejected: Option<String>,
    hits: AtomicU32,
    misses: AtomicU32,
    /// Held while saving.
    saved: Mutex<Saved>,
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

/// A compiler that records what it compiles in `serializer`.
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
    /// The serializer the cache's compiler records into, when the cache has a path.
    fn serializer(
        device: &ProtocolObject<dyn MTLDevice>,
        path: Option<&Path>,
    ) -> Option<Obj<Serializer>> {
        path?;
        let desc = MTL4PipelineDataSetSerializerDescriptor::new();
        // Binaries alone: with descriptors captured too, serializing an archive fails
        // without an error (macOS 27.0.1).
        desc.setConfiguration(MTL4PipelineDataSetSerializerConfiguration::CaptureBinaries);
        Some(Obj(device.newPipelineDataSetSerializerWithDescriptor(&desc)))
    }

    /// Opens the cache at `path`. A missing, damaged or foreign file starts it empty; so does one
    /// whose archive was written for another device or OS, which the next save replaces, or one
    /// Metal refuses, which is removed. `shader_validation` says whether Metal validates shaders.
    pub(super) fn open(
        device: &ProtocolObject<dyn MTLDevice>,
        path: Option<&Path>,
        shader_validation: bool,
    ) -> Result<PipelineCache, Error> {
        let serializer = PipelineCache::serializer(device, path);
        let compiler = new_compiler(device, serializer.as_deref())?;
        let mut cache = PipelineCache {
            path: path.map(Path::to_path_buf),
            identity: identity(device),
            archive: Mutex::default(),
            records: Mutex::default(),
            saving: RwLock::default(),
            compiler,
            serializer,
            shader_validation,
            loaded: false,
            rejected: None,
            hits: AtomicU32::new(0),
            misses: AtomicU32::new(0),
            saved: Mutex::default(),
            computes: Mutex::default(),
            renders: Mutex::default(),
            binaries: Mutex::default(),
            compiling: Mutex::default(),
            compiled: Condvar::new(),
        };
        let Some(path) = path else {
            return Ok(cache);
        };
        let file = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(cache),
            Err(e) => {
                cache.rejected = Some(format!("unreadable: {e}"));
                return Ok(cache);
            }
        };
        let archive = match decode(&file, &cache.identity) {
            Ok(payload) => payload,
            Err(why) => {
                log::info!("pipeline cache {}: file ignored ({why})", path.display());
                cache.rejected = Some(why);
                return Ok(cache);
            }
        };
        let header = archive_header(&cache.identity);
        let Some(listed) = archive.strip_prefix(&header[..]) else {
            let why =
                "its archive was written for another device or OS, or in another layout".to_owned();
            log::warn!("pipeline cache {}: {why}", path.display());
            cache.rejected = Some(why);
            return Ok(cache);
        };
        let Some((keys, binaries)) = split_keys(listed) else {
            let why = "its list of archived pipelines is cut short".to_owned();
            log::warn!("pipeline cache {}: {why}", path.display());
            cache.rejected = Some(why);
            return Ok(cache);
        };
        let file = beside(path, "mtl4archive");
        let opened = std::fs::write(&file, binaries)
            .map_err(|e| e.to_string())
            .and_then(|()| {
                device
                    .newArchiveWithURL_error(&url(&file))
                    .map_err(|e| e.localizedDescription().to_string())
            });
        match opened {
            Ok(a) => {
                log::info!(
                    "pipeline cache {}: {} bytes loaded",
                    path.display(),
                    binaries.len()
                );
                cache.archive = Mutex::new(Some(Held {
                    archive: Obj(a),
                    file,
                    keys,
                }));
                cache.loaded = true;
                mark_used(path);
            }
            Err(e) => {
                let _ = std::fs::remove_file(&file);
                let why = format!("Metal refused its archive ({e})");
                log::warn!("pipeline cache {}: {why}", path.display());
                cache.rejected = Some(why);
                let _ = std::fs::remove_file(path);
            }
        }
        Ok(cache)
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

    /// The pipeline of `key`: this session's, else compiled, with the archive to look its
    /// binary up in when the archive holds it (a hit), refused with `cached_only` when neither
    /// holds it. `from_archive` asks the archive alone; `compile` compiles with the given
    /// compiler and options. `record` describes it for later saves. The second value says whether
    /// it was a hit, which the caller counts ([`PipelineCache::count`]) once it holds the whole
    /// pipeline: a ray tracing pipeline is one entry over its binary functions and launch kernels.
    fn get<T: Message>(
        &self,
        key: blake3::Hash,
        cached_only: bool,
        record: impl FnOnce() -> Record,
        session: &Mutex<HashMap<blake3::Hash, Obj<T>>>,
        from_archive: impl FnOnce(&Archive) -> Option<Retained<T>>,
        compile: impl FnOnce(&Compiler, Option<&MTL4CompilerTaskOptions>) -> Result<Retained<T>, Error>,
    ) -> Result<(Obj<T>, bool), Error> {
        let counted = self.path.is_some();
        let _guard = self.begin_compile(key);
        if let Some(p) = lock(session).get(&key) {
            return Ok((p.clone(), true));
        }
        let _saving = self.saving.read().unwrap_or_else(PoisonError::into_inner);
        let archive = lock(&self.archive)
            .as_ref()
            .filter(|h| h.keys.contains(&key))
            .map(|h| h.archive.clone());
        let turn = self.turn();
        let archived = archive
            .as_ref()
            .and_then(|a| from_archive(a).map(|p| (a, p)));
        let hit = archived.is_some();
        let (raw, held) = match archived {
            Some((archive, found)) => {
                let options = MTL4CompilerTaskOptions::new();
                options.setLookupArchives(Some(&NSArray::from_slice(&[&**archive])));
                // Compiled again so the serializer records it, taking the binary from the
                // archive; the archive's own copy serves when that fails.
                match compile(&self.compiler, Some(&options)) {
                    Ok(p) => (p, true),
                    Err(_) => (found, false),
                }
            }
            None if cached_only => return Err(Error::CompileRequired),
            None => (compile(&self.compiler, None)?, true),
        };
        drop(turn);
        if counted {
            lock(&self.records).push(Entry {
                key,
                record: record(),
                held,
            });
        }
        let raw = Obj(raw);
        lock(session).insert(key, raw.clone());
        Ok((raw, hit))
    }

    /// Counts a pipeline created through the cache as a hit or a miss, once the serializer
    /// holds all of it, so a save that sees the count writes it.
    pub(super) fn count(&self, hit: bool) {
        if self.path.is_some() {
            if hit { &self.hits } else { &self.misses }.fetch_add(1, Ordering::Release);
        }
    }
}

impl Drop for PipelineCache {
    fn drop(&mut self) {
        let archive = self.archive.get_mut().map(Option::take);
        if let Ok(Some(Held { archive, file, .. })) = archive {
            drop(archive);
            let _ = std::fs::remove_file(file);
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
        let record = || Record::Compute(Obj(desc.clone()));
        let (p, hit) = c.get(
            key,
            cached_only,
            record,
            &c.computes,
            |archive| {
                archive
                    .newComputePipelineStateWithDescriptor_error(desc)
                    .ok()
            },
            |compiler, options| super::pipeline::compile_compute(compiler, desc, options, name),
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
        let record = || Record::Linked(Obj(desc.clone()), Obj(linking.clone()));
        c.get(
            key,
            cached_only,
            record,
            &c.computes,
            |archive| {
                archive
                    .newComputePipelineStateWithDescriptor_dynamicLinkingDescriptor_error(
                        desc, linking,
                    )
                    .ok()
            },
            |compiler, options| {
                compiler
                    .newComputePipelineStateWithDescriptor_dynamicLinkingDescriptor_compilerTaskOptions_error(
                        desc,
                        Some(linking),
                        options,
                    )
                    .map_err(|e| named(metal_error("newComputePipelineState", &e), name))
            },
        )
    }

    /// The binary function `desc` describes, through the cache: compiled once per `key`, its
    /// binary looked up in the archive, as a pipeline's; and whether it was a hit, a part of a
    /// ray tracing pipeline as [`Shared::cached_linked_compute`].
    pub(super) fn cached_binary(
        &self,
        key: blake3::Hash,
        cached_only: bool,
        desc: &Retained<MTL4BinaryFunctionDescriptor>,
        name: &str,
    ) -> Result<(Obj<BinaryFunction>, bool), Error> {
        let c = &self.pipeline_cache;
        let record = || Record::Binary(Obj(desc.clone()));
        c.get(
            key,
            cached_only,
            record,
            &c.binaries,
            |archive| archive.newBinaryFunctionWithDescriptor_error(desc).ok(),
            |compiler, options| {
                compiler
                    .newBinaryFunctionWithDescriptor_compilerTaskOptions_error(desc, options)
                    .map_err(|e| named(metal_error("newBinaryFunction", &e), name))
            },
        )
    }

    /// The render pipeline of `key` through the cache, as [`Shared::cached_compute`].
    pub(super) fn cached_render(
        &self,
        key: blake3::Hash,
        cached_only: bool,
        from_archive: impl FnOnce(&Archive) -> Option<Retained<RenderState>>,
        compile: impl FnOnce(
            &Compiler,
            Option<&MTL4CompilerTaskOptions>,
        ) -> Result<Retained<RenderState>, Error>,
        desc: Retained<MTL4PipelineDescriptor>,
    ) -> Result<Obj<RenderState>, Error> {
        let c = &self.pipeline_cache;
        let record = || Record::Render(Obj(desc));
        let (p, hit) = c.get(key, cached_only, record, &c.renders, from_archive, compile)?;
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
    /// Writes the pipeline cache to the path given at device creation, replacing the file
    /// whole: every pipeline compiled since the device opened, hits included. Does nothing
    /// without a path, or when no pipeline has missed the cache since the device opened it or
    /// last wrote it. Safe to call from several threads and processes at once: each writes a
    /// whole file and the last one stays.
    pub fn save_pipeline_cache(&self) -> Result<(), Error> {
        let _zone = crate::zone!("save pipeline cache");
        let cache = &self.shared.pipeline_cache;
        let (Some(path), Some(serializer)) = (&cache.path, &cache.serializer) else {
            return Ok(());
        };
        let mut saved = lock(&cache.saved);
        let misses = cache.misses.load(Ordering::Acquire);
        if misses == saved.misses {
            return Ok(());
        }
        // The archive is serialized beside the file, before `write` would create its directory.
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| Error::Io {
                path: dir.to_path_buf(),
                source: e,
            })?;
        }
        let _saving = cache.saving.write().unwrap_or_else(PoisonError::into_inner);
        let mut records = lock(&cache.records);
        let turn = cache.turn();
        // The pipelines an earlier save took out of the serializer, compiled again from the
        // archive it wrote where it holds them, quick, and from source where it does not: either
        // way recorded again.
        if saved.flushed > 0 {
            let held = lock(&cache.archive);
            let lookup = MTL4CompilerTaskOptions::new();
            if let Some(h) = &*held {
                lookup.setLookupArchives(Some(&NSArray::from_slice(&[&*h.archive])));
            }
            let compiler = &cache.compiler;
            for e in &mut records[..saved.flushed] {
                let archived = held.as_ref().is_some_and(|h| h.keys.contains(&e.key));
                let options = archived.then_some(&*lookup);
                let again = match &e.record {
                    Record::Compute(d) => compiler
                        .newComputePipelineStateWithDescriptor_compilerTaskOptions_error(
                            d, options,
                        )
                        .map(drop),
                    Record::Linked(d, l) => compiler
                        .newComputePipelineStateWithDescriptor_dynamicLinkingDescriptor_compilerTaskOptions_error(
                            d,
                            Some(l),
                            options,
                        )
                        .map(drop),
                    Record::Binary(d) => compiler
                        .newBinaryFunctionWithDescriptor_compilerTaskOptions_error(d, options)
                        .map(drop),
                    Record::Render(d) => compiler
                        .newRenderPipelineStateWithDescriptor_compilerTaskOptions_error(
                            d, options,
                        )
                        .map(drop),
                };
                e.held = again.is_ok();
                if let Err(e) = again {
                    log::warn!("pipeline cache: compiling a saved pipeline again failed: {e}");
                }
            }
        }
        let keys: Vec<blake3::Hash> = records.iter().filter(|e| e.held).map(|e| e.key).collect();
        let file = beside(path, &format!("{}.mtl4archive", saved.archives + 1));
        let serialized = serializer
            .serializeAsArchiveAndFlushToURL_error(&url(&file))
            .map_err(|e| metal_error("serializeAsArchiveAndFlushToURL", &e));
        drop(turn);
        // The serializer is empty from here on, so a save after one that fails below records
        // them again.
        saved.flushed = records.len();
        let binaries = serialized.and_then(|()| {
            std::fs::read(&file).map_err(|e| Error::Io {
                path: file.clone(),
                source: e,
            })
        });
        let binaries = match binaries {
            Ok(b) => b,
            Err(e) => {
                let _ = std::fs::remove_file(&file);
                return Err(e);
            }
        };
        let mut payload = archive_header(&cache.identity).to_vec();
        payload.extend_from_slice(&(keys.len() as u32).to_le_bytes());
        for k in &keys {
            payload.extend_from_slice(k.as_bytes());
        }
        payload.extend_from_slice(&binaries);
        let bytes = encode(&cache.identity, &payload);
        if let Err(e) = write(path, &bytes) {
            let _ = std::fs::remove_file(&file);
            return Err(e);
        }
        // Later lookups, and the next save, read the archive just written.
        match self.shared.device.newArchiveWithURL_error(&url(&file)) {
            Ok(a) => {
                let old = lock(&cache.archive).replace(Held {
                    archive: Obj(a),
                    file,
                    keys: keys.into_iter().collect(),
                });
                if let Some(old) = old {
                    let Held { archive, file, .. } = old;
                    drop(archive);
                    let _ = std::fs::remove_file(file);
                }
            }
            Err(e) => {
                let _ = std::fs::remove_file(&file);
                log::warn!(
                    "pipeline cache: Metal refused the archive just saved: {}",
                    e.localizedDescription()
                );
            }
        }
        saved.misses = misses;
        saved.archives += 1;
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
