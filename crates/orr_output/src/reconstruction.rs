//! Ray reconstruction apart from what runs it: what a view asks for, what the renderer reads back
//! and the two traits a backend implements.

use orr_gpu::{CommandList, GpuPtr, Texture};
use orr_scene::{ExposureState, GlowRange, ViewDesc};

use crate::{Error, Result};

/// How a lit view goes through ray reconstruction when the renderer has it. Without it, or under
/// a lighting debug view or the accumulation reference, the view renders one noisy path per
/// pixel at the output extent, each render through its own point of the pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reconstruction {
    /// No ray reconstruction: the view renders at the output extent.
    Off,
    /// Deep Learning Anti-Aliasing: DLSS's best and most expensive mode, which renders at the
    /// output extent. Only this request runs it, and a backend without it refuses it.
    Dlaa,
    /// At the render size the backend gives this quality for the output extent.
    Upscale(UpscaleQuality),
    /// At this render size, which keeps the output's aspect ratio. A backend may refuse sizes it
    /// doesn't run at; [`ReconstructionSupport::scale`] gives the range where it reports one.
    RenderExtent([u32; 2]),
}

impl Default for Reconstruction {
    fn default() -> Self {
        Self::Upscale(UpscaleQuality::default())
    }
}

/// How far below its output a view renders: a named mode, or the one that suits the output
/// resolution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum UpscaleQuality {
    /// The backend's choice for the output resolution.
    #[default]
    Auto,
    /// This mode at every output resolution.
    Fixed(UpscaleMode),
}

/// A named ratio of output to render resolution, which the backend turns into a render size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UpscaleMode {
    /// The highest render resolution of the four.
    Quality,
    /// Between [`Self::Quality`] and [`Self::Performance`].
    Balanced,
    /// Between [`Self::Balanced`] and [`Self::UltraPerformance`].
    Performance,
    /// The lowest render resolution of the four.
    UltraPerformance,
}

/// What a view's ray reconstruction runs as.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReconstructionMode {
    /// [`Reconstruction::Dlaa`]: at the output extent.
    Dlaa,
    /// In this named mode.
    Upscale(UpscaleMode),
    /// From a backend without named modes, at the view's render extent.
    RenderExtent,
}

/// What a backend offers on its device.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReconstructionSupport {
    /// The device runs the backend's ray reconstruction; views render without it otherwise.
    pub available: bool,
    /// It runs [`Reconstruction::Dlaa`].
    pub dlaa: bool,
    /// The smallest output width and height it takes. A smaller view renders without it.
    pub min_output: [u32; 2],
    /// The smallest and largest output over render resolution it takes, where it reports them.
    pub scale: Option<[f32; 2]>,
}

/// Guides a backend reads besides those [`ReconstructionInputs`] always holds, and how it takes
/// surfaces that glow.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GuideReads {
    /// [`ReconstructionInputs::roughness`].
    pub roughness: bool,
    /// [`ReconstructionInputs::specular_hit_distance`].
    pub specular_hit_distance: bool,
    /// [`ReconstructionInputs::depth_of_field_guide`].
    pub depth_of_field_guide: bool,
    /// [`ReconstructionInputs::depth_change`].
    pub depth_change: bool,
    /// The range [`ReconstructionInputs`]' albedos and color have where surfaces glow.
    pub glow: Option<GlowRange>,
}

/// Makes ray reconstruction features on one device.
pub trait ReconstructionBackend: Send {
    /// Read once, when the backend is given to the renderer.
    fn support(&self) -> ReconstructionSupport;

    /// The optional guides its features read, which views then hold. Read with
    /// [`support`](Self::support).
    fn reads(&self) -> GuideReads {
        GuideReads::default()
    }

    /// A feature for `output` at the render size of `quality`. May wait for setup on the Render
    /// queue, so call it on that queue's owner thread.
    fn feature(
        &self,
        output: [u32; 2],
        quality: UpscaleQuality,
    ) -> Result<Box<dyn ReconstructionFeature>>;

    /// [`feature`](Self::feature) at the render size `render`.
    fn feature_at(
        &self,
        render: [u32; 2],
        output: [u32; 2],
    ) -> Result<Box<dyn ReconstructionFeature>>;

    /// [`feature`](Self::feature) for [`Reconstruction::Dlaa`], from a backend whose
    /// [`support`](Self::support) has [`dlaa`](ReconstructionSupport::dlaa).
    fn dlaa(&self, _output: [u32; 2]) -> Result<Box<dyn ReconstructionFeature>> {
        Err(Error::DlaaUnavailable)
    }
}

/// One view's ray reconstruction at a fixed render and output size. Dropping it releases its
/// resources once everything submitted before the drop has completed.
pub trait ReconstructionFeature: Send {
    /// What it runs as. A backend with named modes reports the one it runs in, which for a
    /// render size given to [`ReconstructionBackend::feature_at`] may be the nearest.
    fn mode(&self) -> ReconstructionMode;

    /// Render resolution, fixed for the feature's lifetime.
    fn render_size(&self) -> [u32; 2];

    /// Output resolution, fixed for the feature's lifetime.
    fn output_size(&self) -> [u32; 2];

    /// The jitter offset for `frame`, in render pixels, each axis in [-0.5, 0.5). The projection
    /// places each pixel's sample at the pixel center minus this value on both axes, with y
    /// pointing down.
    fn jitter(&self, frame: u64) -> [f32; 2];

    /// Texture LOD bias for the render resolution.
    fn mip_bias(&self) -> f32;

    /// Records the evaluation into `list`, on a compute-capable queue of the feature's device.
    /// The inputs' formats first show here, and stay the same for the feature's lifetime.
    fn record(
        &mut self,
        list: &mut CommandList<'_>,
        inputs: &ReconstructionInputs<'_>,
    ) -> Result<()>;
}

/// Ray reconstruction's inputs at render resolution and its output at output resolution: all a
/// backend may use, of which it ignores the rest. Every texture is 2D with one mip and one layer,
/// and has sampled or storage usage.
#[derive(Clone, Copy)]
pub struct ReconstructionInputs<'a> {
    /// Pre-exposed HDR radiance.
    pub color: &'a Texture,
    /// The exposure [`Self::color`] was rendered with. The pre-exposure keeps still while the view
    /// adapts, so a backend whose filtering depends on how bright the picture is shown reads
    /// [`level`](ExposureState::level).
    pub exposure: GpuPtr<ExposureState>,
    /// Radiance before the transparency layer.
    pub color_before_transparency: Option<&'a Texture>,
    /// Reverse-Z device depth.
    pub depth: &'a Texture,
    /// Unjittered motion, previous UV minus current UV.
    pub motion: &'a Texture,
    /// R16F: the linear depth in m that what each pixel shows had in the last frame's view, less
    /// its depth now; 0 for the sky, where the backend [`reads`](ReconstructionBackend::reads) it.
    pub depth_change: Option<&'a Texture>,
    /// RGBA16F diffuse albedo of the surface each pixel shows, subsurface included; 0.5 on sky
    /// pixels. It holds the surface's pre-exposed emission too, up to 1 or the backend's
    /// [`GuideReads::glow`].
    pub diffuse_albedo: &'a Texture,
    /// RGBA16F specular albedo of the surface each pixel shows; 0 on sky pixels.
    pub specular_albedo: &'a Texture,
    /// World-space normal in RGB, linear roughness in A.
    pub normal_roughness: &'a Texture,
    /// R16F linear roughness alone, where the backend [`reads`](ReconstructionBackend::reads)
    /// it.
    pub roughness: Option<&'a Texture>,
    /// Motion of reflected surfaces, in the same units as [`Self::motion`].
    pub specular_motion: &'a Texture,
    /// R16F m from each primary surface to what its mirror reflection hits, where the guides
    /// follow the reflection; infinite toward the sky, 0 elsewhere, where
    /// [`Self::specular_motion`] is the surface's own. An alternative to
    /// `specular_motion`, where the backend [`reads`](ReconstructionBackend::reads) it.
    pub specular_hit_distance: Option<&'a Texture>,
    /// Premultiplied color with coverage in alpha, composited after denoising.
    pub transparency: Option<&'a Texture>,
    /// R16F: how much of each pixel's radiance changed in ways the other guides don't show,
    /// such as depth of field on the guide path ([`DofPath::Guide`](crate::DofPath::Guide)),
    /// where the backend [`reads`](ReconstructionBackend::reads) it.
    pub depth_of_field_guide: Option<&'a Texture>,
    /// The reconstructed radiance, at output resolution.
    pub output: &'a Texture,
    /// Drops the history.
    pub reset: bool,
    /// The view as it rendered: its camera, and its jitter from
    /// [`ReconstructionFeature::jitter`].
    pub view: &'a ViewDesc,
}
