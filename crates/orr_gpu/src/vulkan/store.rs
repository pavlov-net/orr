//! The pipeline store: a directory with a file per pipeline, named by what the pipeline is
//! created from, that holds the driver's binaries of it (`VK_KHR_pipeline_binary`).
//!
//! A pipeline created from its binaries compiles nothing, whichever program made them. The
//! file's name covers the driver's global key, which changes with whatever its binaries depend
//! on beyond the create info: the driver itself and the device's features and extensions. So
//! programs and releases that differ in any of it use files of their own beside each other's.
//!
//! A process writes a pipeline's file when it compiles the pipeline, so a killed process keeps
//! what it finished. A kill while writing leaves a bad checksum, which reads as a miss. The file
//! stays locked from before the compile until it is written, and another process that wants the
//! pipeline waits for that instead of compiling too. The system drops the lock of a process that
//! dies.

use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, Write};
use std::mem::DropGuard;
use std::path::{Path, PathBuf};

use lye::vk;

use crate::Error;
use crate::cache_file::{Identity, decode, encode, mark_used};

pub(super) struct PipelineStore {
    dir: PathBuf,
    binary_fn: lye::khr::pipeline_binary::Device,
    identity: Identity,
    /// The driver's global key.
    global: Vec<u8>,
}

/// Binaries the driver made from a pipeline's file, for its creation.
pub(super) struct Binaries<'a> {
    store: &'a PipelineStore,
    handles: Vec<vk::PipelineBinaryKHR>,
}

impl Binaries<'_> {
    pub(super) fn info(&self) -> vk::PipelineBinaryInfoKHR<'_> {
        vk::PipelineBinaryInfoKHR::default().pipeline_binaries(&self.handles)
    }
}

impl Drop for Binaries<'_> {
    fn drop(&mut self) {
        self.store.destroy(&self.handles);
    }
}

/// How the store has a pipeline created.
pub(super) enum From<'a> {
    /// From its binaries.
    Binaries(&'a Binaries<'a>),
    /// By a compile whose binaries the driver keeps for the store to take.
    Captured,
    /// From the driver's own cache, or not at all.
    DriverCache,
}

impl PipelineStore {
    /// Opens the store in `dir`, making the directory. `None` when the driver has no global key.
    pub(super) fn open(
        dir: &Path,
        binary_fn: lye::khr::pipeline_binary::Device,
        identity: Identity,
    ) -> Option<Self> {
        if let Err(e) = std::fs::create_dir_all(dir) {
            log::warn!("pipeline store {}: {e}", dir.display());
        }
        let mut global = vk::PipelineBinaryKeyKHR::default();
        // SAFETY: without a create info this asks for the global key.
        if let Err(e) = unsafe { binary_fn.get_pipeline_key(None, &mut global) } {
            log::warn!("pipeline store: vkGetPipelineKeyKHR failed ({e:?})");
            return None;
        }
        Some(Self {
            dir: dir.to_path_buf(),
            binary_fn,
            identity,
            global: key_bytes(&global).to_vec(),
        })
    }

    /// Whether the store has a file of any pipeline.
    pub(super) fn holds_files(&self) -> bool {
        std::fs::read_dir(&self.dir).is_ok_and(|entries| {
            entries.flatten().any(|entry| {
                let path = entry.path();
                let key = path.file_stem().and_then(|stem| stem.to_str());
                key.is_some_and(|key| blake3::Hash::from_hex(key).is_ok())
            })
        })
    }

    /// The driver's global key, for the keys of pipelines.
    pub(super) fn global_key(&self) -> &[u8] {
        &self.global
    }

    /// Creates the pipeline with `key` by `create`: from its file, else by a compile, which
    /// writes the file. Without `compiles` it comes from its file or the driver's own cache, or
    /// this fails. Returns whether it came without compiling.
    pub(super) fn create<T>(
        &self,
        key: blake3::Hash,
        compiles: bool,
        pipeline: impl Fn(&T) -> vk::Pipeline,
        create: impl Fn(From<'_>) -> Result<T, Error>,
    ) -> Result<(T, bool), Error> {
        let path = self.dir.join(key.to_hex().as_str()).with_extension("bin");
        // Without the lock first: processes that load the same pipelines don't hold each other up.
        // While another writes the file, Windows refuses the read and the checksum fails elsewhere.
        if let Some(made) = File::open(&path)
            .ok()
            .and_then(|mut file| self.stored(&mut file, &path, &create))
        {
            mark_used(&path);
            return Ok((made, true));
        }
        if !compiles {
            return create(From::DriverCache).map(|made| (made, true));
        }
        let locked = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .and_then(|file| file.lock().map(|()| file));
        let mut file = match locked {
            Ok(file) => file,
            Err(e) => {
                log::warn!("pipeline store {}: {e}", path.display());
                return create(From::Captured).map(|made| (made, false));
            }
        };
        // Another process may have written it while this one waited.
        if let Some(made) = self.stored(&mut file, &path, &create) {
            return Ok((made, true));
        }
        let made = create(From::Captured)?;
        // The pipeline exists whether or not the store takes it.
        match self.captured(pipeline(&made)) {
            Ok(payload) => {
                let bytes = encode(&self.identity, &payload);
                let written = file
                    .rewind()
                    .and_then(|()| file.set_len(0))
                    .and_then(|()| file.write_all(&bytes));
                if let Err(e) = written {
                    log::warn!("pipeline store {}: {e}", path.display());
                }
            }
            Err(e) => log::warn!("pipeline store: the driver gave no binaries ({e:?})"),
        }
        Ok((made, false))
    }

    /// The pipeline from `file`, or `None` when the file has none that the driver takes.
    fn stored<T>(
        &self,
        file: &mut File,
        path: &Path,
        create: &impl Fn(From<'_>) -> Result<T, Error>,
    ) -> Option<T> {
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).ok()?;
        let payload = decode(&bytes, &self.identity).ok()?;
        let refused = |e: &dyn std::fmt::Display| {
            log::warn!(
                "pipeline store {}: the driver refused it ({e})",
                path.display()
            );
        };
        let binaries = self
            .binaries(&unpack(payload)?)
            .inspect_err(|e| refused(e))
            .ok()?;
        create(From::Binaries(&binaries))
            .inspect_err(|e| refused(e))
            .ok()
    }

    fn binaries(&self, parts: &[Part<'_>]) -> Result<Binaries<'_>, vk::Result> {
        let keys: Vec<_> = parts.iter().map(|p| p.key).collect();
        let data: Vec<_> = parts
            .iter()
            .map(|p| vk::PipelineBinaryDataKHR {
                data_size: p.data.len(),
                p_data: p.data.as_ptr().cast_mut().cast::<c_void>(),
                ..Default::default()
            })
            .collect();
        let parts = vk::PipelineBinaryKeysAndDataKHR::default()
            .pipeline_binary_keys(&keys)
            .pipeline_binary_data(&data);
        let info = vk::PipelineBinaryCreateInfoKHR::default().keys_and_data_info(&parts);
        let mut handles = vec![vk::PipelineBinaryKHR::null(); keys.len()];
        let mut out = vk::PipelineBinaryHandlesInfoKHR::default().pipeline_binaries(&mut handles);
        // SAFETY: data that passed `decode` came from vkGetPipelineBinaryDataKHR on this device,
        // driver and global key, which the file's name covers; the driver only reads it.
        let made = unsafe {
            self.binary_fn
                .create_pipeline_binaries(&info, None, &mut out)
        };
        let binaries = Binaries {
            store: self,
            handles,
        };
        made.map(|()| binaries)
    }

    /// The binaries of `pipeline`, which was created with `CAPTURE_DATA_KHR`, as a file's
    /// payload. The driver lets go of what it kept for them.
    fn captured(&self, pipeline: vk::Pipeline) -> Result<Vec<u8>, vk::Result> {
        let _release = DropGuard::new((), |()| {
            let info = vk::ReleaseCapturedPipelineDataInfoKHR::default().pipeline(pipeline);
            // SAFETY: the pipeline was created with CAPTURE_DATA_KHR and is released once.
            let released = unsafe { self.binary_fn.release_captured_pipeline_data(&info, None) };
            if let Err(e) = released {
                log::warn!("pipeline store: vkReleaseCapturedPipelineDataKHR failed ({e:?})");
            }
        });
        let info = vk::PipelineBinaryCreateInfoKHR::default().pipeline(pipeline);
        let mut count = vk::PipelineBinaryHandlesInfoKHR::default();
        // SAFETY: the pipeline was created with CAPTURE_DATA_KHR; without room for handles this
        // asks for their count.
        unsafe {
            self.binary_fn
                .create_pipeline_binaries(&info, None, &mut count)
        }?;
        let mut handles = vec![vk::PipelineBinaryKHR::null(); count.pipeline_binary_count as usize];
        let mut out = vk::PipelineBinaryHandlesInfoKHR::default().pipeline_binaries(&mut handles);
        // SAFETY: as above, with room for every handle.
        let made = unsafe {
            self.binary_fn
                .create_pipeline_binaries(&info, None, &mut out)
        };
        let handles = DropGuard::new(handles, |handles| self.destroy(&handles));
        made?;
        let mut payload = Vec::new();
        for &binary in handles.iter() {
            let info = vk::PipelineBinaryDataInfoKHR::default().pipeline_binary(binary);
            let mut key = vk::PipelineBinaryKeyKHR::default();
            // SAFETY: the binary is live.
            let data = unsafe { self.binary_fn.get_pipeline_binary_data(&info, &mut key) }?;
            pack(&mut payload, key_bytes(&key), &data);
        }
        Ok(payload)
    }

    fn destroy(&self, binaries: &[vk::PipelineBinaryKHR]) {
        for &binary in binaries {
            // SAFETY: the binary is this device's, and the call that used it has returned. Null is
            // ignored.
            unsafe { self.binary_fn.destroy_pipeline_binary(binary, None) };
        }
    }
}

fn key_bytes<'a>(key: &'a vk::PipelineBinaryKeyKHR<'_>) -> &'a [u8] {
    &key.key[..key.key_size as usize]
}

/// A binary in a file's payload.
struct Part<'a> {
    key: vk::PipelineBinaryKeyKHR<'static>,
    data: &'a [u8],
}

/// Adds a binary to a payload: the lengths of its key and data, then both.
fn pack(payload: &mut Vec<u8>, key: &[u8], data: &[u8]) {
    payload.extend_from_slice(&(key.len() as u64).to_le_bytes());
    payload.extend_from_slice(&(data.len() as u64).to_le_bytes());
    payload.extend_from_slice(key);
    payload.extend_from_slice(data);
}

/// The binaries of a payload, in the order they were added. `None` unless it holds some, whole.
fn unpack(mut payload: &[u8]) -> Option<Vec<Part<'_>>> {
    let mut parts = Vec::new();
    while !payload.is_empty() {
        let (lengths, rest) = payload.split_first_chunk::<16>()?;
        let length = |at: usize| {
            let bytes = lengths[at..at + 8].try_into().expect("8 bytes");
            usize::try_from(u64::from_le_bytes(bytes)).ok()
        };
        let (bytes, rest) = rest.split_at_checked(length(0)?)?;
        let (data, rest) = rest.split_at_checked(length(8)?)?;
        let mut key = vk::PipelineBinaryKeyKHR::default();
        key.key.get_mut(..bytes.len())?.copy_from_slice(bytes);
        key.key_size = bytes.len() as u32;
        parts.push(Part { key, data });
        payload = rest;
    }
    (!parts.is_empty()).then_some(parts)
}
