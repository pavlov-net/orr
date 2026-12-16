//! An archive's Metal IO file, which holds its [`Codec::MetalIo`](crate::Codec::MetalIo) blobs.
//!
//! Its decoded bytes hold each blob from a multiple of [`METAL_IO_CHUNK`], zeros up to the next
//! blob, and last the blake3 hash of the bytes before it, which the archive's
//! [`Header::metal_io_hash`](crate::Header::metal_io_hash) also holds.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

pub use orr_io::{MetalIoDone as MetalIoLoad, MetalIoMethod};

/// Decoded bytes of each chunk of a Metal IO file, which decompresses alone; blobs start on one.
pub const METAL_IO_CHUNK: u32 = 64 << 10;

/// The Metal IO file of the archive at `archive`: its path with `.mtlio` added.
pub fn metal_io_path(archive: &Path) -> PathBuf {
    let mut s = OsString::from(archive.as_os_str());
    s.push(".mtlio");
    s.into()
}
