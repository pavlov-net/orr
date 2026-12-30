//! What output does with one view each frame.

use orr_scene::LensDistortion;

use crate::{
    AutoWhiteBalance, CalibrationPattern, DofPath, Exposure, Grade, Gt7Params, LocalExposure,
    Reconstruction,
};

/// Output's settings for one view, passed with each render of it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ViewOutput {
    /// Whether and how the view goes through ray reconstruction.
    pub reconstruction: Reconstruction,
    /// How the view is exposed.
    pub exposure: Exposure,
    /// Off by default.
    pub white_balance: Option<AutoWhiteBalance>,
    /// Off by default: GT7's global operator is the target look.
    pub local_exposure: Option<LocalExposure>,
    /// The exposure bias and color matrix applied after metering.
    pub grade: Grade,
    /// The tone mapper's parameters.
    pub gt7: Gt7Params,
    /// Quality settings of the camera effects.
    pub post: PostQuality,
    /// A hook warps the image: the view's hooks get the display's distortion field, which
    /// frame generation reads. A lens with distortion turns the field on too.
    pub distortion_field: bool,
    /// A debug view shown in place of the tonemapped image.
    pub debug: OutputDebug,
}

impl ViewOutput {
    /// The part of the view's `lens` distortion that tonemap applies: none under a
    /// calibration pattern.
    pub fn lens_distortion(&self, lens: Option<LensDistortion>) -> Option<LensDistortion> {
        lens.filter(|_| !matches!(self.debug, OutputDebug::Pattern(_)))
    }
}

/// Quality settings of the camera effects that the view's lens turns on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostQuality {
    /// Samples per pixel along the blur, in symmetric pairs.
    pub motion_blur_samples: u32,
    /// How far a straight streak reaches each way at most, as a fraction of the output width: what
    /// moves farther blurs too little. Longer streaks spread the samples thinner, so they need more
    /// of them to stay smooth. The arcs of what turns have no such limit.
    pub motion_blur_radius: f32,
    /// Rings of the half-resolution depth-of-field gathers; ring k holds 8k samples.
    pub dof_rings: u32,
    /// Where depth of field runs.
    pub dof_path: DofPath,
    /// Depth of field fills what out-of-focus foreground hides from lighting's background
    /// layer, traced past the foreground from the mask the view's last pass wrote
    /// ([`OutputView::dof_hole_mask`](crate::OutputView::dof_hole_mask)), instead of guessing
    /// it from the background around it. Off by default.
    pub dof_ray_hole_fill: bool,
    /// How glare convolves the radiance with the diaphragm's PSF.
    pub glare: GlareMethod,
    /// Halvings to the resolution glare runs at: 1 (half resolution) or 2. For the bands it
    /// is the pyramid's first level.
    pub glare_first_level: u32,
}

/// How glare convolves the radiance with the diaphragm's PSF.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GlareMethod {
    /// A band pyramid with per-channel weights fitted to the PSF's energy in rings: radially
    /// symmetric, without the spikes.
    #[default]
    Bands,
    /// FFT convolution with the PSF itself: the blades' diffraction spikes and the far tail,
    /// out to 4/9 of the image's height. Costlier in time and memory (about 100 MB at 4K).
    Fft,
}

impl Default for PostQuality {
    fn default() -> Self {
        Self {
            motion_blur_samples: 35,
            motion_blur_radius: 0.03,
            dof_rings: 4,
            dof_path: DofPath::AfterRr,
            dof_ray_hole_fill: false,
            glare: GlareMethod::Bands,
            glare_first_level: 1,
        }
    }
}

/// Debug views in place of the tonemapped image.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum OutputDebug {
    /// The tonemapped image.
    #[default]
    None,
    /// Exposed and graded radiance in the display's primaries, without GT7.
    Linear,
    /// A calibration pattern in place of the view.
    Pattern(CalibrationPattern),
    /// Each pixel's exposed luminance in stops from mid gray: blue below, green at, red
    /// above, saturating at six stops.
    ExposureHeatmap,
}
