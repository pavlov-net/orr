//! Metal IO files: files that Apple's `MTLIOCompressionContext` writes and Metal's IO command
//! queues read, decompressing chunk by chunk as they load a range of the decoded bytes. Only Apple
//! platforms have them; elsewhere every call fails with [`io::ErrorKind::Unsupported`].

use std::io;
use std::ptr::NonNull;

/// How a Metal IO file is compressed: Apple's `MTLIOCompressionMethod`, whose values the
/// discriminants are.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MetalIoMethod {
    /// zlib's deflate.
    Zlib = 0,
    /// Apple's LZFSE.
    Lzfse = 1,
    /// LZ4.
    Lz4 = 2,
    /// LZMA.
    Lzma = 3,
    /// Apple's LZBitmap.
    LzBitmap = 4,
}

impl MetalIoMethod {
    /// Every method, in the order of their values.
    pub const ALL: [Self; 5] = [
        Self::Zlib,
        Self::Lzfse,
        Self::Lz4,
        Self::Lzma,
        Self::LzBitmap,
    ];

    /// The method's `MTLIOCompressionMethod` value.
    pub fn code(self) -> u32 {
        self as u32
    }

    /// The method of `MTLIOCompressionMethod` value `code`.
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }

    /// The method's lowercase name: `zlib`, `lzfse`, `lz4`, `lzma` or `lzbitmap`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Zlib => "zlib",
            Self::Lzfse => "lzfse",
            Self::Lz4 => "lz4",
            Self::Lzma => "lzma",
            Self::LzBitmap => "lzbitmap",
        }
    }

    /// The method named `name` (see [`Self::name`]).
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.name() == name)
    }
}

/// What a [`MetalIoLoad`] calls once its bytes have landed, or with why they didn't, on a
/// thread of Metal's.
pub type MetalIoDone = Box<dyn FnOnce(io::Result<()>) + Send>;

/// A load of the `len` decoded bytes from `offset` of a [`MetalIoFile`] to `dst`.
pub struct MetalIoLoad {
    /// The first decoded byte.
    pub offset: u64,
    /// The decoded bytes to load.
    pub len: usize,
    /// Where they go.
    pub dst: NonNull<u8>,
    /// Called once they have landed.
    pub done: MetalIoDone,
}

#[cfg(target_vendor = "apple")]
pub use apple::{MetalIoFile, MetalIoWriter};
#[cfg(not(target_vendor = "apple"))]
pub use unsupported::{MetalIoFile, MetalIoWriter};

#[cfg(target_vendor = "apple")]
mod apple {
    use std::ffi::{CString, c_void};
    use std::fs::File;
    use std::io::{self, BufWriter, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::ptr::NonNull;
    use std::sync::Mutex;

    use block2::RcBlock;
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_foundation::{NSString, NSURL};
    use objc2_metal::{
        MTLCreateSystemDefaultDevice, MTLDevice, MTLIOCommandBuffer, MTLIOCommandQueue,
        MTLIOCommandQueueDescriptor, MTLIOCompressionContextAppendData, MTLIOCompressionMethod,
        MTLIOCompressionStatus, MTLIOCreateCompressionContext, MTLIOFileHandle,
        MTLIOFlushAndDestroyCompressionContext, MTLIOStatus,
    };

    use super::{MetalIoLoad, MetalIoMethod};

    fn error(what: impl std::fmt::Display) -> io::Error {
        io::Error::other(format!("Metal IO: {what}"))
    }

    fn method(m: MetalIoMethod) -> MTLIOCompressionMethod {
        MTLIOCompressionMethod(m.code() as isize)
    }

    /// An open Metal IO file and the IO command queue that reads it.
    pub struct MetalIoFile {
        queue: Retained<ProtocolObject<dyn MTLIOCommandQueue>>,
        handle: Retained<ProtocolObject<dyn MTLIOFileHandle>>,
    }

    impl MetalIoFile {
        /// Opens the Metal IO file at `path`, compressed with `m`, on the system's default
        /// Metal device.
        pub fn open(path: &Path, m: MetalIoMethod) -> io::Result<Self> {
            let device = MTLCreateSystemDefaultDevice().ok_or_else(|| error("no Metal device"))?;
            let url = NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()));
            let handle = device
                .newIOFileHandleWithURL_compressionMethod_error(&url, method(m))
                .map_err(|e| error(format!("{}: {}", path.display(), e.localizedDescription())))?;
            let queue = device
                .newIOCommandQueueWithDescriptor_error(&MTLIOCommandQueueDescriptor::new())
                .map_err(|e| error(e.localizedDescription()))?;
            Ok(Self { queue, handle })
        }

        /// Loads the decoded bytes from `offset` into `dst` and waits for them.
        pub fn read(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
            let Some(at) = NonNull::new(dst.as_mut_ptr()) else {
                return Ok(());
            };
            if dst.is_empty() {
                return Ok(());
            }
            let cb = self.queue.commandBuffer();
            // SAFETY: `dst` holds `dst.len()` bytes, which only this load writes until it
            // completes, and the wait below outlasts it.
            unsafe { self.encode(&cb, offset, at, dst.len()) };
            cb.commit();
            cb.waitUntilCompleted();
            status(&cb)
        }

        /// Hands `loads` to Metal in one command buffer, as one for each costs more than the
        /// load of a small blob. They land together, and fail together where one does.
        ///
        /// # Safety
        ///
        /// Each `dst` holds `len` bytes, which stay valid, and which nothing else reads or
        /// writes, until its `done` is called.
        pub unsafe fn load(&self, loads: Vec<MetalIoLoad>) {
            let cb = self.queue.commandBuffer();
            let mut done = Vec::with_capacity(loads.len());
            for l in loads {
                if l.len > 0 {
                    // SAFETY: the caller's contract.
                    unsafe { self.encode(&cb, l.offset, l.dst, l.len) };
                }
                done.push(l.done);
            }
            let done = Mutex::new(done);
            let handler =
                RcBlock::new(move |cb: NonNull<ProtocolObject<dyn MTLIOCommandBuffer>>| {
                    // SAFETY: Metal passes the command buffer that completed.
                    let result = status(unsafe { cb.as_ref() }).map_err(|e| e.to_string());
                    let done = std::mem::take(
                        &mut *done
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner),
                    );
                    for done in done {
                        done(result.clone().map_err(io::Error::other));
                    }
                });
            // SAFETY: the handler is a block of the type Metal calls, which Metal copies.
            unsafe { cb.addCompletedHandler(RcBlock::as_ptr(&handler)) };
            cb.commit();
        }

        /// Encodes a load of `len` bytes from `offset` to `dst` into `cb`.
        ///
        /// # Safety
        ///
        /// `dst` holds `len` bytes until the load completes.
        unsafe fn encode(
            &self,
            cb: &ProtocolObject<dyn MTLIOCommandBuffer>,
            offset: u64,
            dst: NonNull<u8>,
            len: usize,
        ) {
            // SAFETY: the caller's contract.
            unsafe {
                cb.loadBytes_size_sourceHandle_sourceHandleOffset(
                    dst.cast::<c_void>(),
                    len,
                    &self.handle,
                    offset as usize,
                );
            }
        }
    }

    fn status(cb: &ProtocolObject<dyn MTLIOCommandBuffer>) -> io::Result<()> {
        match cb.status() {
            MTLIOStatus::Complete => Ok(()),
            MTLIOStatus::Cancelled => Err(error("load canceled")),
            _ => Err(error(cb.error().map_or_else(
                || "load failed".into(),
                |e| e.localizedDescription().to_string(),
            ))),
        }
    }

    /// Writes a Metal IO file through Apple's compression context. The context reads appended
    /// bytes only when it flushes, from where they were appended, so they gather in a scratch
    /// file beside the output, mapped and handed to the context at [`MetalIoWriter::finish`].
    pub struct MetalIoWriter {
        path: PathBuf,
        method: MetalIoMethod,
        chunk: usize,
        scratch: PathBuf,
        raw: BufWriter<File>,
    }

    impl MetalIoWriter {
        /// Starts the Metal IO file at `path`, compressed with `m` in chunks of `chunk` decoded
        /// bytes; nothing is at `path` until [`MetalIoWriter::finish`].
        pub fn create(path: &Path, m: MetalIoMethod, chunk: usize) -> io::Result<Self> {
            let mut scratch = path.as_os_str().to_owned();
            scratch.push(".raw");
            let scratch = PathBuf::from(scratch);
            let raw = File::options()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&scratch)?;
            Ok(Self {
                path: path.to_owned(),
                method: m,
                chunk,
                scratch,
                raw: BufWriter::with_capacity(1 << 20, raw),
            })
        }

        /// Appends `bytes` to the decoded bytes.
        pub fn append(&mut self, bytes: &[u8]) -> io::Result<()> {
            self.raw.write_all(bytes)
        }

        /// Compresses the decoded bytes into the file.
        pub fn finish(mut self) -> io::Result<()> {
            self.raw.flush()?;
            let raw = self.raw.get_ref();
            let len = usize::try_from(raw.metadata()?.len()).map_err(io::Error::other)?;
            let path = CString::new(self.path.as_os_str().as_bytes())
                .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
            let map = Map::new(raw, len)?;
            // SAFETY: `path` is a valid C string for the call.
            let context = unsafe {
                MTLIOCreateCompressionContext(
                    NonNull::new(path.as_ptr().cast_mut()).expect("a C string"),
                    method(self.method),
                    self.chunk,
                )
            };
            if context.is_null() {
                return Err(error("cannot create the compression context"));
            }
            // SAFETY: the context is live; the mapping holds `len` bytes and outlives the
            // flush, which reads them.
            let status = unsafe {
                if let Some(at) = map.at {
                    MTLIOCompressionContextAppendData(context, at, len);
                }
                MTLIOFlushAndDestroyCompressionContext(context)
            };
            drop(map);
            match status {
                MTLIOCompressionStatus::Complete => Ok(()),
                _ => Err(error("cannot write the file")),
            }
        }
    }

    impl Drop for MetalIoWriter {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.scratch);
        }
    }

    /// A read-only mapping of a file's first `len` bytes; none for an empty file.
    struct Map {
        at: Option<NonNull<c_void>>,
        len: usize,
    }

    impl Map {
        fn new(file: &File, len: usize) -> io::Result<Self> {
            if len == 0 {
                return Ok(Self { at: None, len });
            }
            // SAFETY: a fresh private read-only mapping of an open file's bytes.
            let at = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if at == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                at: NonNull::new(at),
                len,
            })
        }
    }

    impl Drop for Map {
        fn drop(&mut self) {
            if let Some(at) = self.at {
                // SAFETY: the mapping this made, unmapped once.
                unsafe { libc::munmap(at.as_ptr(), self.len) };
            }
        }
    }
}

#[cfg(not(target_vendor = "apple"))]
mod unsupported {
    use std::io;
    use std::path::Path;

    use super::{MetalIoLoad, MetalIoMethod};

    fn unsupported() -> io::Error {
        io::Error::new(
            io::ErrorKind::Unsupported,
            "Metal IO files are read and written only on Apple platforms",
        )
    }

    /// An open Metal IO file: never on this platform.
    pub struct MetalIoFile(());

    impl MetalIoFile {
        /// Fails: Metal IO files open only on Apple platforms.
        pub fn open(_: &Path, _: MetalIoMethod) -> io::Result<Self> {
            Err(unsupported())
        }

        /// Unreachable: no file opens.
        pub fn read(&self, _: u64, _: &mut [u8]) -> io::Result<()> {
            Err(unsupported())
        }

        /// Unreachable: no file opens.
        ///
        /// # Safety
        ///
        /// None.
        pub unsafe fn load(&self, loads: Vec<MetalIoLoad>) {
            for l in loads {
                (l.done)(Err(unsupported()));
            }
        }
    }

    /// Writes a Metal IO file: never on this platform.
    pub struct MetalIoWriter(());

    impl MetalIoWriter {
        /// Fails: Metal IO files are written only on Apple platforms.
        pub fn create(_: &Path, _: MetalIoMethod, _: usize) -> io::Result<Self> {
            Err(unsupported())
        }

        /// Unreachable: no file is created.
        pub fn append(&mut self, _: &[u8]) -> io::Result<()> {
            Err(unsupported())
        }

        /// Unreachable: no file is created.
        pub fn finish(self) -> io::Result<()> {
            Err(unsupported())
        }
    }
}
