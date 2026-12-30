//! File loads, which Vulkan lacks ([`crate::Caps::file_loads`] is false).

use std::convert::Infallible;
use std::io;
use std::path::Path;

use orr_io::MetalIoMethod;

use super::{CommandList, Device, Texture};
use crate::{Error, GpuPtr, TextureRegion, TimelinePoint};

/// A file open for loads straight into buffers and textures; Vulkan opens none.
pub struct IoFile {
    never: Infallible,
}

impl Device {
    /// Fails: Vulkan has no file loads.
    pub fn open_io_file(
        &self,
        path: &Path,
        method: Option<MetalIoMethod>,
    ) -> Result<IoFile, Error> {
        let _ = method;
        Err(Error::Io {
            path: path.to_owned(),
            source: io::Error::new(io::ErrorKind::Unsupported, "Vulkan has no file loads").into(),
        })
    }

    /// Never called: Vulkan opens no [`IoFile`].
    pub fn read_io_file(&self, file: &IoFile, offset: u64, dst: &mut [u8]) -> Result<(), Error> {
        let _ = (offset, dst);
        match file.never {}
    }

    /// Succeeds: Vulkan has no file loads.
    pub fn check_file_loads(&self, points: &[TimelinePoint]) -> Result<(), Error> {
        let _ = points;
        Ok(())
    }
}

impl CommandList<'_> {
    /// Never called: Vulkan opens no [`IoFile`].
    pub fn load_from_file(&mut self, file: &IoFile, offset: u64, dst: GpuPtr<u8>, bytes: u64) {
        let _ = (offset, dst, bytes);
        match file.never {}
    }

    /// Never called: Vulkan opens no [`IoFile`].
    pub fn load_rows_to_texture_from_file(
        &mut self,
        file: &IoFile,
        offset: u64,
        dst: &Texture,
        region: &TextureRegion,
        row_texels: u32,
    ) {
        let _ = (offset, dst, region, row_texels);
        match file.never {}
    }
}
