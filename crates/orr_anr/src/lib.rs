//! [Apex Neural Rendering](https://github.com/apex-compute/ANR) (ANR): neural ray reconstruction,
//! super resolution and frame generation on [Vulkan](https://www.vulkan.org/), for GPUs of NVIDIA,
//! AMD and Intel.
//!
//! Applications using `orr` or `orr_output` get ANR through `orr_output`'s `anr` feature
//! (re-exported as `orr_output::anr`) rather than calling this crate directly.
//!
//! # Direct usage
//!
//! Create the [`orr_gpu::Device`] with [`AnrSdk::device_hooks`], then [`AnrSdk::new`] on it, and see
//! what the GPU runs with [`AnrSdk::support`]. Each effect is made for a fixed render and output
//! size and records into [`orr_gpu::CommandList`]s:
//!
//! - [`RayReconstruction`] denoises and upscales path-traced radiance from [`RrInputs`].
//! - [`SuperResolution`] upscales or anti-aliases color that is not path traced from [`SrInputs`].
//! - [`FrameGeneration`] generates images between rendered ones from [`FgInputs`].
//!
//! # The SDK
//!
//! The SDK is not part of this crate. The build reads its headers from the directory `ANR_SDK`
//! names. Without it the crate still compiles and [`AnrSdk::new`] returns [`AnrError::NoSdk`]. At run
//! time ANR's library is loaded from the executable's directory, or else from `ANR_SDK`.
//!
//! The crate is empty for targets where `orr_gpu` has no Vulkan backend.

// Without Vulkan the crate is empty, but rustdoc still renders the links above.
#![cfg_attr(target_vendor = "apple", allow(rustdoc::broken_intra_doc_links))]
#![cfg(not(target_vendor = "apple"))]

#[cfg(not(anr))]
#[path = "absent.rs"]
mod api;
#[cfg(anr)]
mod api;
mod error;
mod sdk;
#[cfg(anr)]
mod sys;

pub use error::AnrError;
pub use sdk::{
    AnrDeviceHooks, AnrSdk, FgCamera, FgInputs, FrameGeneration, RayReconstruction, RrInputs,
    SrInputs, SuperResolution,
};

/// What ANR runs on a device.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Support {
    /// The most times ray reconstruction enlarges each axis; `None` where it doesn't run.
    pub rr: Option<f32>,
    /// The most times super resolution enlarges each axis; `None` where it doesn't run.
    pub sr: Option<f32>,
    /// The most generated frames per rendered frame; 0 where frame generation doesn't run.
    pub max_generated: u32,
}
