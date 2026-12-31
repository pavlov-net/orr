//! Display output for orr: everything between a view's lit radiance and the window.
//!
//! Applications rendering through `orr` reach this crate as `orr::output`, configuring each view
//! with [`ViewOutput`] (exposure, [`Grade`], [`PostQuality`], [`Reconstruction`]) and each
//! window with [`Display`] and [`DisplayRequest`]. Renderers built directly on `orr_output`
//! drive [`OutputKernels`] and [`OutputView`] themselves.
//!
//! # Post-processing chain
//!
//! [`OutputKernels`] records a view's output passes each frame, keeping persistent per-view
//! state in an [`OutputView`] and reading settings from [`ViewOutput`]. The chain runs at output
//! resolution on images alternating in [`ChainImages`]:
//!
//! 1. Ray reconstruction denoises and upscales path-traced radiance through a
//!    [`ReconstructionBackend`]; non-path-traced views go through an [`UpscaleBackend`] instead.
//!    [`Reconstruction`] selects what a view asks for. [`OutputKernels::relight`] before it tells
//!    when its history should start over because the scene's light changed.
//! 2. The application's [`HookPoint::SceneReferred`] hook runs with inputs from
//!    [`OutputKernels::hook_inputs`].
//! 3. [`ExposurePass`] meters and adapts [`Exposure`], with optional [`LocalExposure`] and
//!    [`AutoWhiteBalance`], reporting [`ExposureTelemetry`].
//! 4. Lens effects enabled on the view: [`MotionBlurPass`], [`DepthOfFieldPass`] and
//!    [`GlarePass`], controlled by [`PostQuality`].
//! 5. [`TonemapPass`] applies [`Grade`] and
//!    [GT7 tone mapping](https://blog.selfshadow.com/publications/s2025-shading-course/pdi/s2025_pbs_pdi_slides.pdf)
//!    ([`Gt7Params`]), writing display-linear color for [`ResolvedDisplay`], followed by the
//!    [`HookPoint::DisplayLinear`] hook.
//! 6. [`ComposePass`] encodes the image for the display. The present thread later blends the UI
//!    layer drawn by [`UiPass`] over each presented image.
//!
//! # Display and presentation
//!
//! [`Display`] owns a window's swapchain and present thread. The render thread draws into the
//! [`DisplayFrame`] it opens; the present thread composes the UI layer, runs frame generation
//! through a [`FrameGenerationBackend`] at [`FrameGenerationMode`], and presents. Combine a
//! [`DisplayRequest`] with OS monitor metadata from [`window`] to obtain a [`ResolvedDisplay`].
//! Use [`Accumulator`] to average a still view across frames.
//!
//! # Exporting images and films
//!
//! A view's [`ScreenshotRequest`] captures one frame as a [`Screenshot`], of what the display shows
//! or of the scene's own light, which [`Screenshot::save`] writes as PNG or EXR. A [`Recording`]
//! writes frame after frame as a video or as numbered PNGs, with what each took to render, from a
//! [`Display::offscreen`], which shows its frames to the application as [`DisplayImage`]s in place of
//! a window.
//!
//! # Backends and feature flags
//!
//! Backend crates are re-exported here as modules:
//!
//! - [`window`] — watches what the OS reports for the window's display (`orr_window`).
//! - `dlss` *(default feature `dlss`)* — [NVIDIA DLSS](https://github.com/NVIDIA/DLSS) through
//!   NGX on Vulkan targets (no-op on Apple targets).
//! - `metalfx` *(default feature `metalfx`)* —
//!   [MetalFX](https://developer.apple.com/documentation/metalfx) on Apple targets, with
//!   `MetalFx` as its backend (no-op off Apple targets).
//! - `oidn` *(default feature `oidn`)* — the temporal denoiser of
//!   [Open Image Denoise 3](https://www.openimagedenoise.org/) on Vulkan targets, with `Oidn` as
//!   its backend, for GPUs without DLSS (no-op on Apple targets). The application brings the
//!   network's weights.
//! - `anr` — [ANR](https://github.com/apex-compute/ANR)'s ray reconstruction, upscaling and frame
//!   generation on Vulkan targets, with `Anr` as its backend (no-op on Apple targets). The
//!   application brings ANR's SDK.
//! - `dlss-debug-overlay` — loads NGX development DLLs to draw the DLSS overlay.
//! - `pcl-stats` — emits Windows PCL Stats markers alongside Reflex.

mod accumulate;
#[cfg(any(
    all(feature = "metalfx", target_vendor = "apple"),
    all(feature = "anr", not(target_vendor = "apple"))
))]
mod anchor;
#[cfg(all(feature = "anr", not(target_vendor = "apple")))]
mod anr_backend;
mod display;
#[cfg(all(feature = "dlss", not(target_vendor = "apple")))]
mod dlss_backend;
mod dof;
mod export;
mod exposure;
mod fft_glare;
mod frame_generation;
mod glare;
mod glare_tables;
mod gt7;
mod hooks;
mod local_exposure;
#[cfg(all(feature = "metalfx", target_vendor = "apple"))]
mod metalfx_backend;
#[cfg(any(
    all(feature = "metalfx", target_vendor = "apple"),
    all(any(feature = "anr", feature = "oidn"), not(target_vendor = "apple"))
))]
mod modes;
mod motion_blur;
#[cfg(all(feature = "oidn", not(target_vendor = "apple")))]
mod oidn_backend;
mod overlay_front;
mod passes;
#[cfg(all(windows, feature = "pcl-stats"))]
mod pcl_stats;
mod present;
mod reconstruction;
mod relight;
mod ui;
mod upscale;
mod view;
mod white_balance;

mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}

pub use accumulate::{Accumulated, AccumulatedImage, Accumulator};
#[cfg(all(feature = "anr", not(target_vendor = "apple")))]
pub use anr_backend::Anr;
pub use display::{CalibrationPattern, DisplayRequest, PatternLevels, ResolvedDisplay};
pub use dof::{DepthOfFieldPass, DofHoleMask, DofPath};
pub use export::{
    DisplayImage, FrameTimes, Recorded, Recording, RecordingDesc, Screenshot, ScreenshotRequest,
    Srgb8Image,
};
pub use exposure::{
    AutoExposure, CompensationCurve, Exposure, ExposureTelemetry, Grade, GradeCurve, LocalExposure,
    MID_GRAY, MeterWeights, Physiological, SkyTelemetry, ev100_from_exposure, ev100_from_luminance,
    exposure_from_ev100, keyed_ev100, luminance_from_ev100,
};
pub use frame_generation::{
    FrameGenerationBackend, FrameGenerationCamera, FrameGenerationFeature, FrameGenerationInputs,
    FrameGenerationMode, InterpolationCheck,
};
pub use glare::{GlareComposite, GlarePass};
pub use gt7::{GT7_REFERENCE_NITS, Gt7Curve, Gt7Params};
pub use hooks::{
    ChainImages, DistortionField, HookInputs, HookPass, HookPoint, Hooks, Image, hook_requests,
};
#[cfg(all(feature = "metalfx", target_vendor = "apple"))]
pub use metalfx_backend::MetalFx;
pub use motion_blur::MotionBlurPass;
#[cfg(all(feature = "oidn", not(target_vendor = "apple")))]
pub use oidn_backend::Oidn;
#[cfg(all(feature = "anr", not(target_vendor = "apple")))]
pub use orr_anr as anr;
pub use orr_color::Primaries;
#[cfg(all(feature = "dlss", not(target_vendor = "apple")))]
pub use orr_dlss as dlss;
#[cfg(all(feature = "metalfx", target_vendor = "apple"))]
pub use orr_metalfx as metalfx;
#[cfg(all(feature = "oidn", not(target_vendor = "apple")))]
pub use orr_oidn as oidn;
pub use orr_window as window;
pub use overlay_front::OverlayFront;
pub use passes::{
    CapturePass, ComposePass, ComposeRoot, ComposeSource, Denoised, ExposurePass, HookInputsPass,
    OutputKernels, OutputRoots, OutputView, RelightPass, SceneCapturePass, TonemapImages,
    TonemapPass,
};
pub use present::{Display, DisplayFrame, Presented, UI_PASS};
pub use reconstruction::{
    GuideReads, Reconstruction, ReconstructionBackend, ReconstructionFeature, ReconstructionInputs,
    ReconstructionMode, ReconstructionSupport, UpscaleMode, UpscaleQuality,
};
pub use ui::{UiLayer, UiPass};
pub use upscale::{UpscaleBackend, UpscaleFeature, UpscaleInputs};
pub use view::{GlareMethod, OutputDebug, PostQuality, ViewOutput};
pub use white_balance::{AutoWhiteBalance, WHITE_BALANCE_CCT, WHITE_BALANCE_DUV};

/// Errors from orr_output.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// From orr_gpu.
    #[error(transparent)]
    Gpu(#[from] orr_gpu::Error),
    /// The display's present thread failed to start, or stopped.
    #[error("present thread: {0}")]
    Thread(String),
    /// From ANR.
    #[cfg(all(feature = "anr", not(target_vendor = "apple")))]
    #[error(transparent)]
    Anr(#[from] orr_anr::AnrError),
    /// From DLSS.
    #[cfg(all(feature = "dlss", not(target_vendor = "apple")))]
    #[error(transparent)]
    Dlss(#[from] orr_dlss::DlssError),
    /// From MetalFX.
    #[cfg(all(feature = "metalfx", target_vendor = "apple"))]
    #[error(transparent)]
    MetalFx(#[from] orr_metalfx::Error),
    /// From Open Image Denoise.
    #[cfg(all(feature = "oidn", not(target_vendor = "apple")))]
    #[error(transparent)]
    Oidn(#[from] orr_oidn::Error),
    /// A [`Recording`] of the file can't be made or went wrong.
    #[error("recording {}: {problem}", path.display())]
    Recording {
        /// The film's file.
        path: std::path::PathBuf,
        /// What is wrong.
        problem: String,
    },
    /// The device or system lacks something frame generation needs.
    #[error("frame generation needs {0}")]
    FrameGenerationUnavailable(&'static str),
    /// A frame generation mode the backend can't run: [`FrameGenerationMode::Fixed`] outside 1
    /// to [`FrameGenerationBackend::max_generated`], [`FrameGenerationMode::Dynamic`] with a
    /// `max` of 0 or a base rate that isn't positive and finite, or a count of generated frames
    /// the backend doesn't produce.
    #[error("frame generation mode {0:?} is out of range for this device")]
    FrameGenerationMode(FrameGenerationMode),
    /// DLAA, or an upscaler's antialiasing at output size, asked of a backend without it.
    #[error("DLAA needs DLSS ray reconstruction")]
    DlaaUnavailable,
    /// From orr_window, watching the display.
    #[error(transparent)]
    Window(#[from] orr_window::Error),
}

/// A result with orr_output's [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;
