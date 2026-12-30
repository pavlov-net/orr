//! The parts of orr_gpu the Metal backend does not implement yet, or that Metal has no
//! counterpart for: crash diagnostics, device-generated commands, cooperative vectors,
//! counter frames and host memory imports. The types mirror the
//! Vulkan backend's; the calls fail, panic, or take handles no call creates.

use std::alloc::Layout;
use std::path::Path;

use super::command::CommandList;
use super::device::Device;
use super::not_implemented;
use super::pipeline::ShaderStage;
use crate::later::Later;
use crate::{
    DiagnosticsReport, Error, Generated, GpuAddress, MatrixConversion, MatrixFormat,
    MeshPipelineDesc,
};

/// What a device records for crash diagnosis. Metal records nothing yet, whatever the mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Diagnostics<'a> {
    /// Device-lost reports from submit records and device fault data on Vulkan; nothing on
    /// Metal.
    #[default]
    Off,
    /// Also GPU breadcrumbs and checkpoints of passes and labels on Vulkan; nothing on Metal.
    Checkpoints,
    /// Checkpoints and Nsight Aftermath crash dumps on Vulkan; nothing on Metal.
    Aftermath {
        /// The directory crash dumps would go to.
        dump_dir: &'a Path,
    },
    /// Leaves off what captures don't support on Vulkan; nothing on Metal.
    Capture,
}

impl Device {
    /// An empty report: Metal records no diagnostics yet.
    pub fn diagnostics_report(&self) -> DiagnosticsReport {
        DiagnosticsReport::default()
    }
}

/// Host memory imported for the GPU to read in place; not on Metal yet, where
/// `newBufferWithBytesNoCopy` would wrap the pages.
pub struct ImportedMemory {
    never: !,
}

impl ImportedMemory {
    /// The device address of the first byte.
    pub fn gpu(&self) -> GpuAddress {
        match self.never {}
    }

    /// Bytes imported.
    pub fn size(&self) -> u64 {
        match self.never {}
    }

    /// Makes the CPU's writes to the `len` bytes at `offset` visible to work submitted next.
    pub fn flush(&self, offset: u64, len: u64) -> Result<(), Error> {
        let _ = (offset, len);
        match self.never {}
    }
}

impl Device {
    /// Fails: Metal reports [`Caps::host_memory_import`](crate::Caps::host_memory_import) false.
    ///
    /// # Safety
    ///
    /// As on Vulkan: the memory stays allocated, readable and writable, until `keep` is
    /// dropped.
    pub unsafe fn import_host_memory(
        &self,
        ptr: std::ptr::NonNull<u8>,
        len: u64,
        keep: Box<dyn std::any::Any + Send + Sync>,
        name: &str,
    ) -> Result<ImportedMemory, Error> {
        let _ = (ptr, len, keep, name);
        Err(Error::NotImplemented("Device::import_host_memory"))
    }
}

/// Pipelines that GPU-written sequences pick by index; not on Metal yet.
pub struct ExecutionSet {
    pub(crate) made: Later<!>,
}

impl ExecutionSet {
    /// Whether using the set makes nothing first.
    pub fn is_made(&self) -> bool {
        self.made.is_made()
    }

    /// Preprocess memory for up to `max` sequences of this set.
    pub fn preprocess_layout(&self, max: u32) -> Result<Layout, Error> {
        let _ = max;
        match *self.made.get()? {}
    }
}

impl Device {
    /// Fails: Metal reports [`Caps::generated_commands`](crate::Caps::generated_commands)
    /// false.
    pub fn create_compute_set(
        &self,
        stages: &[ShaderStage<'_>],
        name: &str,
    ) -> Result<ExecutionSet, Error> {
        let _ = (stages, name);
        Err(Error::NotImplemented("Device::create_compute_set"))
    }

    /// Fails: Metal reports [`Caps::generated_commands`](crate::Caps::generated_commands)
    /// false.
    pub fn create_mesh_set(
        &self,
        descs: &[MeshPipelineDesc<'_>],
        name: &str,
    ) -> Result<ExecutionSet, Error> {
        let _ = (descs, name);
        Err(Error::NotImplemented("Device::create_mesh_set"))
    }
}

impl CommandList<'_> {
    /// Turns `g`'s sequences into commands ahead of [`Self::execute_generated`]; no execution
    /// set exists on Metal.
    pub fn preprocess_generated(&mut self, g: &Generated<'_>) {
        if let Some(set) = self.usable(|| g.set.made.get()) {
            match *set {}
        }
    }

    /// Runs `g`'s sequences; no execution set exists on Metal.
    pub fn execute_generated(&mut self, g: &Generated<'_>, preprocessed: bool) {
        let _ = preprocessed;
        if let Some(set) = self.usable(|| g.set.made.get()) {
            match *set {}
        }
    }
}

impl Device {
    /// Fails: Metal has no cooperative vectors
    /// ([`Caps::cooperative_vector`](crate::Caps::cooperative_vector) is empty).
    pub fn matrix_bytes(
        &self,
        rows: u32,
        columns: u32,
        format: MatrixFormat,
    ) -> Result<u64, Error> {
        let _ = (rows, columns, format);
        Err(Error::NotImplemented("cooperative vectors"))
    }

    /// Fails: Metal has no cooperative vectors.
    pub fn convert_matrix(
        &self,
        c: &MatrixConversion,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<u64, Error> {
        let _ = (c, src, dst);
        Err(Error::NotImplemented("cooperative vectors"))
    }
}

impl CommandList<'_> {
    /// Panics: Metal has no cooperative vectors.
    pub fn convert_matrix(&mut self, c: &MatrixConversion, src: GpuAddress, dst: GpuAddress) {
        let _ = (c, src, dst);
        not_implemented("cooperative vectors")
    }
}
