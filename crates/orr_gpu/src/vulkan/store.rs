//! The pipeline store over the driver's binaries of each pipeline (`VK_KHR_pipeline_binary`),
//! which are a file's payload. A pipeline created from its binaries compiles nothing, whichever
//! program made them.

use std::ffi::c_void;
use std::mem::DropGuard;
use std::path::Path;

use lye::vk;

use crate::Error;
use crate::store::Files;

pub(super) struct PipelineStore {
    files: Files,
    binary_fn: lye::khr::pipeline_binary::Device,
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
    /// Opens the store in `dir`. `full_validation` says whether the device runs at
    /// [`crate::Validation::Full`], whose layer changes what the driver compiles. `None` when the
    /// driver has no global key.
    pub(super) fn open(
        dir: &Path,
        props: &vk::PhysicalDeviceProperties,
        full_validation: bool,
        binary_fn: lye::khr::pipeline_binary::Device,
    ) -> Option<Self> {
        let mut global = vk::PipelineBinaryKeyKHR::default();
        // SAFETY: without a create info this asks for the global key.
        if let Err(e) = unsafe { binary_fn.get_pipeline_key(None, &mut global) } {
            log::warn!("pipeline store: vkGetPipelineKeyKHR failed ({e:?})");
            return None;
        }
        // The global key changes with whatever the driver's binaries depend on beyond the create
        // info: the driver itself and the device's features and extensions.
        let mut scope = Vec::new();
        for v in [props.vendor_id, props.device_id, props.driver_version] {
            scope.extend_from_slice(&v.to_le_bytes());
        }
        scope.extend_from_slice(&props.pipeline_cache_uuid);
        scope.push(u8::from(full_validation));
        scope.extend_from_slice(key_bytes(&global));
        Some(Self {
            files: Files::open(dir, &scope),
            binary_fn,
        })
    }

    /// The driver's key of a pipeline's create info: pipelines with one key have the same
    /// binaries.
    ///
    /// # Safety
    ///
    /// `info` is a valid create info of a pipeline of this device.
    pub(super) unsafe fn driver_key(&self, info: *const c_void) -> Result<Vec<u8>, Error> {
        let create = vk::PipelineCreateInfoKHR {
            p_next: info.cast_mut(),
            ..Default::default()
        };
        let mut key = vk::PipelineBinaryKeyKHR::default();
        // SAFETY: the caller's.
        unsafe { self.binary_fn.get_pipeline_key(Some(&create), &mut key) }
            .map_err(Error::vk("vkGetPipelineKeyKHR"))?;
        Ok(key_bytes(&key).to_vec())
    }

    /// The name of the file of the pipeline `key` tells apart from others.
    pub(super) fn name(&self, key: &blake3::Hash) -> blake3::Hash {
        self.files.name(key)
    }

    /// Creates the pipeline whose file is `name` by `create`: from its file, else by a compile,
    /// which writes the file. Without `compiles` it comes from its file or the driver's own cache,
    /// or this fails. Returns whether it came without compiling.
    pub(super) fn create<T>(
        &self,
        name: &blake3::Hash,
        compiles: bool,
        pipeline: impl Fn(&T) -> vk::Pipeline,
        create: impl Fn(From<'_>) -> Result<T, Error>,
    ) -> Result<(T, bool), Error> {
        let load = |payload: &[u8]| {
            let parts = unpack(payload).ok_or("its list of binaries is cut short")?;
            let binaries = self.binaries(&parts).map_err(|e| e.to_string())?;
            create(From::Binaries(&binaries)).map_err(|e| e.to_string())
        };
        if let Some(made) = self.files.load(name, load) {
            return Ok((made, true));
        }
        if !compiles {
            return create(From::DriverCache).map(|made| (made, true));
        }
        self.files.compile(name, load, || {
            let made = create(From::Captured)?;
            let payload = self
                .captured(pipeline(&made))
                .inspect_err(|e| log::warn!("pipeline store: the driver gave no binaries ({e:?})"))
                .ok();
            Ok((made, payload))
        })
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
        // SAFETY: a file's payload came from vkGetPipelineBinaryDataKHR on this device, driver and
        // global key, which its name covers; the driver only reads it.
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
