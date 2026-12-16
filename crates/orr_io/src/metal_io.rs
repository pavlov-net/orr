//! Metal IO files: files that Apple's `MTLIOCompressionContext` writes and Metal's IO command
//! queues read, decompressing chunk by chunk as they load a range of the decoded bytes. Only Apple
//! platforms have them; elsewhere every call fails with [`io::ErrorKind::Unsupported`].

use std::io;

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

/// What a [`MetalIoFile::load`] calls once its bytes have landed, or with why they didn't, on a
/// thread of Metal's.
pub type MetalIoDone = Box<dyn FnOnce(io::Result<()>) + Send>;

#[cfg(target_vendor = "apple")]
pub use apple::{MetalIoFile, MetalIoWriter};
#[cfg(not(target_vendor = "apple"))]
pub use unsupported::{MetalIoFile, MetalIoWriter};

#[cfg(target_vendor = "apple")]
mod apple {
    use std::ffi::{CString, c_void};
    use std::io;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr::NonNull;
    use std::sync::Mutex;

    use block2::RcBlock;
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_foundation::{NSString, NSURL};
    use objc2_metal::{
        MTLCreateSystemDefaultDevice, MTLDevice, MTLIOCommandBuffer, MTLIOCommandQueue,
        MTLIOCommandQueueDescriptor, MTLIOCompressionContext, MTLIOCompressionContextAppendData,
        MTLIOCompressionMethod, MTLIOCompressionStatus, MTLIOCreateCompressionContext,
        MTLIOFileHandle, MTLIOFlushAndDestroyCompressionContext, MTLIOStatus,
    };

    use super::{MetalIoDone, MetalIoMethod};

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

        /// Loads the `len` decoded bytes from `offset` to `dst` and calls `done` once they have
        /// landed, or with why they didn't.
        ///
        /// # Safety
        ///
        /// `dst` holds `len` bytes, which stay valid, and which nothing else reads or writes,
        /// until `done` is called.
        pub unsafe fn load(&self, offset: u64, dst: NonNull<u8>, len: usize, done: MetalIoDone) {
            if len == 0 {
                done(Ok(()));
                return;
            }
            let cb = self.queue.commandBuffer();
            // SAFETY: the caller's contract.
            unsafe { self.encode(&cb, offset, dst, len) };
            let done = Mutex::new(Some(done));
            let handler =
                RcBlock::new(move |cb: NonNull<ProtocolObject<dyn MTLIOCommandBuffer>>| {
                    // SAFETY: Metal passes the command buffer that completed.
                    let result = status(unsafe { cb.as_ref() });
                    if let Some(done) = done
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take()
                    {
                        done(result);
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

    /// Writes a Metal IO file through Apple's compression context.
    pub struct MetalIoWriter {
        context: MTLIOCompressionContext,
    }

    // SAFETY: the compression context is used by one thread at a time, through `&mut self`.
    unsafe impl Send for MetalIoWriter {}

    impl MetalIoWriter {
        /// Creates the Metal IO file at `path`, compressed with `m` in chunks of `chunk` decoded
        /// bytes.
        pub fn create(path: &Path, m: MetalIoMethod, chunk: usize) -> io::Result<Self> {
            let path = CString::new(path.as_os_str().as_bytes())
                .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
            let path = NonNull::new(path.as_ptr().cast_mut()).expect("a C string");
            // SAFETY: `path` is a valid C string for the call.
            let context = unsafe { MTLIOCreateCompressionContext(path, method(m), chunk) };
            if context.is_null() {
                return Err(error("cannot create the compression context"));
            }
            Ok(Self { context })
        }

        /// Appends `bytes` to the decoded bytes.
        pub fn append(&mut self, bytes: &[u8]) {
            if bytes.is_empty() {
                return;
            }
            let at = NonNull::from(bytes).cast::<c_void>();
            // SAFETY: the context is live and `bytes` is valid for the call, which copies it.
            unsafe { MTLIOCompressionContextAppendData(self.context, at, bytes.len()) };
        }

        /// Compresses what is left and closes the file.
        pub fn finish(mut self) -> io::Result<()> {
            let context = std::mem::replace(&mut self.context, std::ptr::null_mut());
            // SAFETY: the context is live, and this is its last use.
            match unsafe { MTLIOFlushAndDestroyCompressionContext(context) } {
                MTLIOCompressionStatus::Complete => Ok(()),
                _ => Err(error("cannot write the file")),
            }
        }
    }

    impl Drop for MetalIoWriter {
        fn drop(&mut self) {
            if !self.context.is_null() {
                // SAFETY: the context is live, and this is its last use.
                unsafe { MTLIOFlushAndDestroyCompressionContext(self.context) };
            }
        }
    }
}

#[cfg(not(target_vendor = "apple"))]
mod unsupported {
    use std::io;
    use std::path::Path;
    use std::ptr::NonNull;

    use super::{MetalIoDone, MetalIoMethod};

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
        pub unsafe fn load(&self, _: u64, _: NonNull<u8>, _: usize, done: MetalIoDone) {
            done(Err(unsupported()));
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
        pub fn append(&mut self, _: &[u8]) {}

        /// Unreachable: no file is created.
        pub fn finish(self) -> io::Result<()> {
            Err(unsupported())
        }
    }
}
