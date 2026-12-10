//! Display output for orr: everything between a view's lit radiance and the window.
//!
//! [`OutputKernels`] records a view's output passes each frame, keeping the view's state across
//! frames in an [`OutputView`] and reading its settings from a [`ViewOutput`]. The chain runs at
//! output resolution, on images the view's [`ChainImages`] alternate between:
//!
//! 1. Ray reconstruction denoises and upscales the radiance, through a
//!    [`ReconstructionBackend`]; views that are not path traced go through an
//!    [`UpscaleBackend`] instead. [`Reconstruction`] is what a view asks for.
//! 2. The consumer's [`HookPoint::SceneReferred`] hook, with inputs from
//!    [`OutputKernels::hook_inputs`].
//! 3. [`ExposurePass`] meters and adapts the view's [`Exposure`], with optional
//!    [`LocalExposure`] and [`AutoWhiteBalance`], and reports [`ExposureTelemetry`].
//! 4. Camera effects the view's lens turns on: [`MotionBlurPass`], [`DepthOfFieldPass`] and
//!    [`GlarePass`], at the quality of [`PostQuality`].
//! 5. [`TonemapPass`] applies the [`Grade`] and GT7 ([`Gt7Params`]), writing display-linear
//!    color for the [`ResolvedDisplay`], then the [`HookPoint::DisplayLinear`] hook runs.
//! 6. [`ComposePass`] encodes the image for the display. The present thread later blends the
//!    UI layer a [`UiPass`] drew over each image it presents.
//!
//! A [`Display`] owns a window's swapchain and present thread. The render thread draws each
//! frame into the [`DisplayFrame`] it opens; the present thread composes the frame's UI, runs
//! frame generation through a [`FrameGenerationBackend`] at the [`FrameGenerationMode`], and
//! presents. A [`DisplayRequest`] is what the consumer asks of the display, and with what
//! [`window`] reports for the monitor it resolves to a [`ResolvedDisplay`]. A
//! [`ScreenshotRequest`] captures a view as a [`Screenshot`], and an [`Accumulator`] averages
//! a still view over frames.
//!
//! The backends live in their own crates, re-exported here as modules: [`window`] watches what
//! the OS reports for the display, `dlss` (DLSS through NGX, where the target has Vulkan and the
//! `dlss` feature is on) and `metalfx` (MetalFX on Apple targets with the `metalfx` feature,
//! with `MetalFx` as its backend).

mod accumulate;
mod display;
#[cfg(dlss)]
mod dlss_backend;
mod dof;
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
mod motion_blur;
mod overlay_front;
mod passes;
#[cfg(all(windows, feature = "pcl-stats"))]
mod pcl_stats;
mod present;
mod reconstruction;
mod screenshot;
mod ui;
mod upscale;
mod view;
mod white_balance;

mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}

pub use accumulate::{Accumulated, AccumulatedImage, Accumulator};
pub use display::{CalibrationPattern, DisplayRequest, PatternLevels, ResolvedDisplay};
pub use dof::{DepthOfFieldPass, DofGuideImages, DofHoleMask, DofPath};
pub use exposure::{
    AutoExposure, CompensationCurve, Exposure, ExposureTelemetry, Grade, LocalExposure, MID_GRAY,
    MeterWeights, Physiological, SkyTelemetry, ev100_from_exposure, ev100_from_luminance,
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
pub use motion_blur::{MOTION_BLUR_MAX_RADIUS, MotionBlurPass};
pub use orr_color::Primaries;
#[cfg(dlss)]
pub use orr_dlss as dlss;
#[cfg(all(feature = "metalfx", target_vendor = "apple"))]
pub use orr_metalfx as metalfx;
pub use orr_window as window;
pub use overlay_front::OverlayFront;
pub use passes::{
    CapturePass, ComposePass, ComposeRoot, ComposeSource, ExposurePass, HookInputsPass,
    OutputKernels, OutputRoots, OutputView, SceneCapturePass, TonemapPass,
};
pub use present::{Display, DisplayFrame, Presented, UI_PASS};
pub use reconstruction::{
    GuideReads, Reconstruction, ReconstructionBackend, ReconstructionFeature, ReconstructionInputs,
    ReconstructionMode, ReconstructionSupport, UpscaleMode, UpscaleQuality,
};
pub use screenshot::{Screenshot, ScreenshotRequest};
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
    /// From DLSS.
    #[cfg(dlss)]
    #[error(transparent)]
    Dlss(#[from] orr_dlss::DlssError),
    /// From MetalFX.
    #[cfg(all(feature = "metalfx", target_vendor = "apple"))]
    #[error(transparent)]
    MetalFx(#[from] orr_metalfx::Error),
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
