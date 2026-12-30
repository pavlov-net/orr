#[cfg(not(target_vendor = "apple"))]
use std::fmt;
use std::sync::Arc;

use crate::MemoryKind;

/// An orr_gpu failure.
#[derive(Clone, Debug, thiserror::Error)]
pub enum Error {
    /// The Vulkan loader could not be found or loaded.
    #[cfg(not(target_vendor = "apple"))]
    #[error("Vulkan loader: {0}")]
    Loader(String),
    /// No device offers everything orr requires. Names the first missing item of the best
    /// candidate.
    #[error("no usable GPU: {device} lacks {missing}")]
    Unsupported {
        /// The best candidate's name.
        device: String,
        /// The first thing it lacks.
        missing: String,
    },
    /// No Vulkan 1.4 device was found, or on Apple targets no Metal device.
    #[cfg_attr(not(target_vendor = "apple"), error("no Vulkan 1.4 device"))]
    #[cfg_attr(target_vendor = "apple", error("no Metal device"))]
    NoDevice,
    /// A Vulkan call failed.
    #[cfg(not(target_vendor = "apple"))]
    #[error("{call} failed: {result}")]
    Vulkan {
        /// The function that failed.
        call: &'static str,
        /// What it returned.
        result: VkResult,
    },
    /// The device or host had no memory for the call. Memory freed later can let it succeed.
    #[error(
        "{call}: out of {} memory{}",
        if *.device { "device" } else { "host" },
        .refused.as_ref().map_or_default(|r| format!(" for {r}"))
    )]
    OutOfMemory {
        /// The function that failed, or the limit or budget the allocation passes.
        call: &'static str,
        /// Device memory ran out, not the driver's host memory.
        device: bool,
        /// The allocation that failed; `None` when the call doesn't say.
        refused: Option<Refused>,
    },
    /// A wait ran out of time.
    #[error("timed out")]
    Timeout,
    /// The device was lost.
    #[error("device lost")]
    DeviceLost,
    /// A handle from [`crate::Device::cached_pipelines_only`] asked for a pipeline no cache holds.
    #[error("the pipeline is not in a cache")]
    CompileRequired,
    /// A shader stage does not fit the call.
    #[error("shader: {0}")]
    Shader(String),
    /// A module's code could not be had, or the variant asked for is malformed.
    #[error("{0}")]
    Kernel(#[from] orr_shaders::KernelError),
    /// An environment variable holds a value it does not take, or lacks another it needs.
    #[error("{0}")]
    Environment(String),
    /// An argument breaks a documented rule.
    #[error("invalid argument: {0}")]
    Invalid(String),
    /// The driver cannot import this host memory, which the import's extension lets it
    /// refuse ([`crate::Device::import_host_memory`]).
    #[error("host memory import refused: {0}")]
    ImportRefused(String),
    /// The heap has no free slot.
    #[error("{0} heap is full")]
    HeapFull(&'static str),
    /// Aftermath crash dumps were asked for and cannot be enabled.
    #[cfg(not(target_vendor = "apple"))]
    #[error("Aftermath: {0}")]
    Aftermath(String),
    /// A Metal call failed.
    #[cfg(target_vendor = "apple")]
    #[error("{call} failed: {message}")]
    Metal {
        /// The method that failed.
        call: &'static str,
        /// The error Metal gave.
        message: String,
    },
    /// The Metal backend does not implement the call yet.
    #[cfg(target_vendor = "apple")]
    #[error("the Metal backend does not implement {0} yet")]
    NotImplemented(&'static str),
    /// A file could not be read or written.
    #[error("{}: {source}", path.display())]
    Io {
        /// The file.
        path: std::path::PathBuf,
        /// What went wrong.
        source: Arc<std::io::Error>,
    },
}

/// An allocation that got no memory.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
#[error("{name:?}, {bytes} bytes of {kind:?} memory")]
pub struct Refused {
    /// The name the call gave it.
    pub name: Box<str>,
    /// The bytes it asked for.
    pub bytes: u64,
    /// The memory it asked for.
    pub kind: MemoryKind,
}

/// A Vulkan result code.
#[cfg(not(target_vendor = "apple"))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct VkResult(pub i32);

#[cfg(not(target_vendor = "apple"))]
impl fmt::Display for VkResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&lye::vk::Result::from_raw(self.0), f)
    }
}

#[cfg(not(target_vendor = "apple"))]
impl fmt::Debug for VkResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl Error {
    /// An allocation of `bytes` bytes of `kind` memory for `name` that got none: `call` failed,
    /// or names the limit or budget the allocation passes.
    pub fn no_memory(call: &'static str, name: &str, bytes: u64, kind: MemoryKind) -> Self {
        Self::OutOfMemory {
            call,
            device: true,
            refused: Some(Refused {
                name: name.into(),
                bytes,
                kind,
            }),
        }
    }

    #[cfg(not(target_vendor = "apple"))]
    pub(crate) fn vk(call: &'static str) -> impl FnOnce(lye::vk::Result) -> Error {
        move |r| match r {
            lye::vk::Result::ERROR_DEVICE_LOST => Error::DeviceLost,
            lye::vk::Result::TIMEOUT => Error::Timeout,
            lye::vk::Result::PIPELINE_COMPILE_REQUIRED => Error::CompileRequired,
            lye::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => Error::OutOfMemory {
                call,
                device: true,
                refused: None,
            },
            lye::vk::Result::ERROR_OUT_OF_HOST_MEMORY => Error::OutOfMemory {
                call,
                device: false,
                refused: None,
            },
            r => Error::Vulkan {
                call,
                result: VkResult(r.as_raw()),
            },
        }
    }
}
