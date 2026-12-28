/// A swapchain encoding: the surface format and color space compose writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OutputFormat {
    /// `B8G8R8A8_UNORM` (or `R8G8B8A8_UNORM`) in `SRGB_NONLINEAR`; compose encodes sRGB.
    Sdr,
    /// `A2B10G10R10_UNORM_PACK32` in `HDR10_ST2084`.
    Hdr10Pq,
    /// `R16G16B16A16_SFLOAT` in `EXTENDED_SRGB_LINEAR`; 1.0 = 80 nits.
    ScRgb,
}

/// Mastering display metadata passed to `vkSetHdrMetadataEXT`. Chromaticities are CIE 1931
/// xy, luminance in nits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HdrMetadata {
    /// Red, green, blue.
    pub primaries: [[f32; 2]; 3],
    /// The white point.
    pub white: [f32; 2],
    /// The mastering display's peak luminance.
    pub max_luminance: f32,
    /// The mastering display's black level.
    pub min_luminance: f32,
    /// Maximum content light level; 0 = unknown.
    pub max_cll: f32,
    /// Maximum frame-average light level; 0 = unknown.
    pub max_fall: f32,
}

/// How presents wait for the display.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PresentMode {
    /// `FIFO`: waits for vertical blank.
    Fifo,
    /// `IMMEDIATE`: presents without waiting, tearing allowed. A surface without it gets
    /// `MAILBOX`, which shows the newest image at each vertical blank, or `FIFO`.
    Immediate,
}

/// How to create a [`crate::Swapchain`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwapchainDesc {
    /// At least the largest metered batch plus one; raised to the surface's minimum.
    pub min_images: u32,
    /// The encoding of the images.
    pub format: OutputFormat,
    /// For [`OutputFormat::Hdr10Pq`] and [`OutputFormat::ScRgb`]; ignored for
    /// [`OutputFormat::Sdr`]. Needs [`Caps::hdr_metadata`](crate::Caps::hdr_metadata).
    pub hdr: Option<HdrMetadata>,
    /// How presents wait for the display.
    pub present_mode: PresentMode,
    /// Width and height in pixels, used only when the surface leaves the extent to the
    /// swapchain, until [`WindowExtent::set`](crate::WindowExtent::set).
    pub extent: [u32; 2],
}

impl Default for SwapchainDesc {
    /// Five images of [`OutputFormat::Sdr`] with [`PresentMode::Fifo`], 1280 by 720.
    fn default() -> Self {
        Self {
            min_images: 5,
            format: OutputFormat::Sdr,
            hdr: None,
            present_mode: PresentMode::Fifo,
            extent: [1280, 720],
        }
    }
}

/// The display's refresh as the swapchain reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refresh {
    /// The shortest time between two refreshes; `None` when unknown.
    pub interval: Option<std::time::Duration>,
    /// Variable refresh rate. False when unknown.
    pub variable: bool,
}

/// A Reflex latency marker (`VkLatencyMarkerNV`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LatencyMarker {
    /// The frame's simulation starts.
    SimulationStart,
    /// The frame's simulation ends.
    SimulationEnd,
    /// The frame's render work starts being recorded and submitted.
    RenderSubmitStart,
    /// The frame's last render submit is done.
    RenderSubmitEnd,
    /// The frame's present call starts.
    PresentStart,
    /// The frame's present call returns.
    PresentEnd,
    /// The frame samples input.
    InputSample,
}

/// One frame's latency report (`VkLatencyTimingsFrameReportNV`): times in microseconds on
/// the driver's clock, 0 where nothing was recorded. That clock can step back, so a later
/// marker can show an earlier time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LatencyTimings {
    /// The frame id the markers carried.
    pub frame_id: u64,
    /// [`LatencyMarker::InputSample`].
    pub input_sample: u64,
    /// [`LatencyMarker::SimulationStart`].
    pub simulation_start: u64,
    /// [`LatencyMarker::SimulationEnd`].
    pub simulation_end: u64,
    /// [`LatencyMarker::RenderSubmitStart`].
    pub render_submit_start: u64,
    /// [`LatencyMarker::RenderSubmitEnd`].
    pub render_submit_end: u64,
    /// [`LatencyMarker::PresentStart`].
    pub present_start: u64,
    /// [`LatencyMarker::PresentEnd`].
    pub present_end: u64,
    /// The driver starts work on the frame's submits.
    pub driver_start: u64,
    /// The driver is done with the frame's submits.
    pub driver_end: u64,
    /// The frame's work enters the OS render queue.
    pub os_render_queue_start: u64,
    /// The frame's work leaves the OS render queue.
    pub os_render_queue_end: u64,
    /// The GPU starts the frame's render work.
    pub gpu_render_start: u64,
    /// The GPU finishes the frame's render work.
    pub gpu_render_end: u64,
}
