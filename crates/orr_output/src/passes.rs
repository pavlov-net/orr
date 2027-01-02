//! Output's compute passes, recorded into a command list: hook inputs, exposure and white
//! balance (meter and adapt), local exposure, motion blur, depth of field, glare, tonemap,
//! compose and compose-UI, and screenshot capture.

use std::range::RangeInclusive;

use bytemuck::Pod;
use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, GpuPtr, Hazards, MemoryKind, OutputFormat,
    PipelineJobs, ShaderStage, SpecData, Stages, StorageImageIndex, Texture, TextureIndex,
};
use orr_scene::{
    DepthOfField, Lens, LensDistortion, Projection, SkyStats, ViewArena, ViewConstants,
};

use crate::dof::{DofKernels, DofTargets};
use crate::exposure::{
    COMPENSATION_ENTRIES, GRADE_CURVE_FLOATS, HISTOGRAM_BINS, HISTOGRAM_WORDS_PER_BIN,
    exposure_from_ev100, keyed_ev100,
};
use crate::fft_glare::{FftGlareKernels, FftGlareTargets, FftLayout};
use crate::glare::{GLARE_DISPATCHES, GlareKernels, GlareTargets, ViewGlare, levels};
use crate::hooks::{HOOK_DEPTH, HOOK_MOTION};
use crate::local_exposure::{LOCAL_BINS, LocalKernels, LocalTargets};
use crate::motion_blur::{MotionBlurKernels, MotionBlurTargets};
use crate::relight::Relight;
use crate::shaders::compose;
use crate::shaders::exposure::adapt::{self, AdaptParams, ExposureTelemetryGpu};
use crate::shaders::exposure::meter;
use crate::shaders::hook_inputs;
use crate::shaders::relight::{self, TILES_X, TILES_Y, TileLight};
use crate::shaders::tonemap::{self, TonemapConstants};
use crate::{
    AutoExposure, ChainImages, CompensationCurve, DepthOfFieldPass, DistortionField, DofHoleMask,
    DofPath, Exposure, ExposureTelemetry, GlareComposite, GlareMethod, GlarePass, GradeCurve,
    Gt7Curve, HookInputs, Hooks, MeterWeights, MotionBlurPass, OutputDebug, Primaries,
    ResolvedDisplay, Result, Screenshot, SkyTelemetry, ViewOutput,
};

/// Output's compute pipelines on one device.
pub struct OutputKernels {
    hook_inputs: ComputePipeline,
    meter: ComputePipeline,
    adapt: ComputePipeline,
    relight: ComputePipeline,
    local: LocalKernels,
    motion_blur: MotionBlurKernels,
    dof: DofKernels,
    glare: GlareKernels,
    fft_glare: FftGlareKernels,
    tonemap: ComputePipeline,
    tonemap_hook_source: ComputePipeline,
    compose: ComposeKernel,
    scene_referred: ComputePipeline,
}

/// `ExposureState::initialized` of a view that has set no exposure (`adapt.slang`).
const STATE_UNSET: u32 = 0;
/// Stops an adapting view's pre-exposure may be off its exposure before it steps. A step costs a
/// view its denoised history, so it's rare, and RGBA16F has more room than this on both sides.
const PRE_EXPOSURE_BAND: f32 = 4.0;
/// Stops the pre-exposure rises by at a time while an adapting view has nothing to meter: its
/// light may be below what RGBA16F holds.
const SEARCH_STOPS: f32 = 8.0;
/// Stops below its exposure's level at which RGBA16F still holds a scene well enough to meter it.
const METERED_STOPS: f32 = 12.0;

/// Words of the meter's histogram (`exposure.slang`).
const HISTOGRAM_WORDS: u64 = 2 * HISTOGRAM_WORDS_PER_BIN * HISTOGRAM_BINS as u64 + 3;

/// Byte offsets in `OutputRoots::upload`. Roots sit at 256 B, the uniform-buffer offset
/// alignment.
const TONEMAP_ROOT: u64 = 0;
const TONEMAP_CONSTANTS: u64 = 256;
const METER_ROOT: u64 = 512;
const ADAPT_ROOT: u64 = 768;
const ADAPT_PARAMS: u64 = 1024;
const HOOK_ROOT: u64 = 1280;
const CAPTURE_ROOT: u64 = 1536;
const SCENE_CAPTURE_ROOT: u64 = 1792;
const MOTION_BLUR_ROOT: u64 = 2048;
const DOF_ROOT: u64 = 2304;
const GLARE_ROOTS: u64 = 2816;
const GLARE_ROOT_STRIDE: u64 = 128;
const LOCAL_ROOT: u64 = GLARE_ROOTS + GLARE_DISPATCHES as u64 * GLARE_ROOT_STRIDE;
const COMPENSATION: u64 = LOCAL_ROOT + 256;
const _: () =
    assert!(size_of::<crate::shaders::post::fft_glare::Root>() as u64 <= GLARE_ROOT_STRIDE);
const ZEROS: u64 = COMPENSATION + 4 * COMPENSATION_ENTRIES as u64;
const GRADE_CURVES: u64 = ZEROS + 4 * HISTOGRAM_WORDS;
const BLACK_ROOTS: u64 = (GRADE_CURVES + 3 * 4 * GRADE_CURVE_FLOATS as u64).next_multiple_of(256);
const BLACK_ROOT_STRIDE: u64 = 256;
const RELIGHT_ROOT: u64 = BLACK_ROOTS + 2 * BLACK_ROOT_STRIDE;
const UPLOAD_BYTES: u64 = RELIGHT_ROOT + 256;
const _: () = assert!(size_of::<compose::Root>() as u64 <= BLACK_ROOT_STRIDE);
const _: () =
    assert!(size_of::<crate::shaders::post::dof::Root>() as u64 <= GLARE_ROOTS - DOF_ROOT);
const _: () = assert!(size_of::<crate::shaders::post::glare::Root>() as u64 <= GLARE_ROOT_STRIDE);
const _: () = assert!(
    size_of::<crate::shaders::exposure::local_grid::Root>() as u64 <= COMPENSATION - LOCAL_ROOT
);

/// GPU memory for one view's output passes in one frame. Recording a pass writes its root
/// here, so reuse it only once the list that last recorded with it has completed; an
/// [`OutputView`] keeps one per frame in flight.
pub struct OutputRoots {
    upload: Allocation<u8>,
    histogram: Allocation<u32>,
    histogram_cleared: bool,
    telemetry: Allocation<ExposureTelemetryGpu>,
    telemetry_frame: Option<u64>,
    /// `Exposed::passes` as the pass that left the telemetry began.
    telemetry_exposure: u64,
    /// The frame's light before it was denoised, and that frame.
    tiles: Allocation<TileLight>,
    tiles_frame: Option<u64>,
    white_balance: Allocation<[f32; 4]>,
    compensation: Option<(CompensationCurve, RangeInclusive<f32>)>,
    /// The local exposure grid tonemap slices this frame, as the exposure pass recorded it.
    local: Option<LocalSlice>,
}

/// What tonemap reads to slice a view's local exposure grid.
#[derive(Clone, Copy)]
struct LocalSlice {
    grid: GpuPtr<[f32; 2]>,
    pivot: GpuPtr<[f32; 2]>,
    strength: f32,
    ev_min: f32,
    bin_ev: f32,
    cells: [u32; 2],
}

impl OutputRoots {
    /// Allocates the roots, histogram, white balance state and the readbacks of telemetry and of the
    /// light by tile on `gpu`.
    pub fn new(gpu: &Device) -> Result<Self> {
        let mut upload = gpu.gpu_malloc::<u8>(MemoryKind::Upload, UPLOAD_BYTES, "output roots")?;
        upload.as_mut_slice().expect("upload memory").fill(0);
        Ok(Self {
            upload,
            histogram: gpu.gpu_malloc(MemoryKind::DeviceLocal, HISTOGRAM_WORDS, "histogram")?,
            histogram_cleared: false,
            telemetry: gpu.gpu_malloc(MemoryKind::Readback, 1, "exposure telemetry")?,
            telemetry_frame: None,
            telemetry_exposure: 0,
            tiles: gpu.gpu_malloc(MemoryKind::Readback, 1, "light by tile")?,
            tiles_frame: None,
            white_balance: gpu.gpu_malloc(MemoryKind::DeviceLocal, 3, "white balance")?,
            compensation: None,
            local: None,
        })
    }

    /// Writes `value` at byte `at` of the upload block and returns its address.
    fn put<T: Pod>(&mut self, at: u64, value: &T) -> GpuPtr<T> {
        let bytes = bytemuck::bytes_of(value);
        let slice = self.upload.as_mut_slice().expect("upload memory");
        slice[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
        self.upload.gpu().offset(at).cast()
    }
}

/// Output's state for one view history: its [`OutputRoots`] per frame in flight, the
/// exposure telemetry and the light by tile they read back, what is known of changes of that light,
/// the screenshots being read back, while the view sets
/// a hook the hook inputs, while its shutter is open the motion blur tiles, while its lens
/// has depth of field that effect's images, history and lens state, while it has glare the
/// glare chain, and while it has local exposure that effect's grid.
pub struct OutputView {
    frames: Vec<OutputRoots>,
    captures: Vec<Capture>,
    motion_blur: Option<MotionBlurTargets>,
    dof: Option<DofTargets>,
    glare: Option<ViewGlare>,
    local: Option<LocalTargets>,
    /// The frame the view's exposure state last started over.
    exposure_started: Option<u64>,
    exposed: Exposed,
    /// What the last frame to change it found, and that frame.
    exposed_before: (u64, Exposed),
    relight: Relight,
    device: Device,
}

/// What is known of a view's pre-exposure as its passes are recorded.
#[derive(Clone, Copy, Default)]
struct Exposed {
    /// The pre-exposure the view's newest exposure pass left, where it is known.
    pre_exposure: Option<f32>,
    /// The view's exposure passes so far.
    passes: u64,
    /// The first of them on a frame lit with the pre-exposure, or on the one the view started over on:
    /// telemetry from there on tells it, and whether there is light to meter at it.
    since: u64,
    /// Whether the view's last exposure passes left a step in pre-exposure: for its next frame, then
    /// for the one after.
    steps: [bool; 2],
}

/// The most screenshots a view holds that nothing has taken.
const MAX_SCREENSHOTS: usize = 8;

/// A screenshot recorded into a frame, read back once the frame completes.
struct Capture {
    readback: Allocation<[f32; 4]>,
    shot: Screenshot,
}

impl OutputView {
    /// A view's output state for a renderer with `frames_in_flight`; its effects' targets are
    /// made when a pass first needs them.
    pub fn new(gpu: &Device, frames_in_flight: u32) -> Result<Self> {
        let frames = (0..frames_in_flight.max(1))
            .map(|_| OutputRoots::new(gpu))
            .collect::<Result<_>>()?;
        Ok(Self {
            frames,
            captures: Vec::new(),
            motion_blur: None,
            dof: None,
            glare: None,
            local: None,
            exposure_started: None,
            exposed: Exposed::default(),
            exposed_before: Default::default(),
            relight: Relight::default(),
            device: gpu.clone(),
        })
    }

    /// Tells the view that its exposure state starts over on `frame`: the caller writes the
    /// [`Exposure::start`] of the frame's [`ViewOutput::exposure`] into its slots before the
    /// frame is lit, as at a camera cut. Call it where the write is recorded, whether or not
    /// the frame goes on to its exposure pass.
    pub fn exposure_restarted(&mut self, frame: u64) {
        self.keep_exposed(frame);
        self.exposure_started = Some(frame);
        self.exposed = Exposed {
            passes: self.exposed.passes,
            since: self.exposed.passes,
            ..Exposed::default()
        };
    }

    /// Keeps what `frame` finds before it first changes what is known of the pre-exposure.
    fn keep_exposed(&mut self, frame: u64) {
        if self.exposed_before.0 != frame {
            self.exposed_before = (frame, self.exposed);
        }
    }

    /// Takes back what was recorded for `frame`, whose output passes were never submitted. The
    /// camera effects of the view start over; its exposure goes on from where it was, unless
    /// `frame` started it over, which the caller then does again.
    pub fn lost(&mut self, frame: u64) {
        self.captures.retain(|c| c.shot.frame != frame);
        let roots = self.roots(frame);
        roots.histogram_cleared = false;
        roots.telemetry_frame.take_if(|f| *f == frame);
        roots.tiles_frame.take_if(|f| *f == frame);
        if self.exposed_before.0 == frame {
            self.exposed = self.exposed_before.1;
        }
        self.dof = None;
        self.glare.take_if(|g| !matches!(g, ViewGlare::Bands(..)));
        self.local = None;
    }

    /// Whether this frame is lit with a step in pre-exposure. A history in pre-exposed units that
    /// doesn't rescale, ray reconstruction's, starts over on such a frame. The frame after a start
    /// under auto exposure counts as one, though the pre-exposure stays where nothing was
    /// metered. Read it before the frame's exposure pass.
    ///
    /// The pre-exposure steps on the first frame lit with what an exposure pass left: the next, or
    /// the one after that where exposure is [delayed](ExposurePass::delayed).
    pub fn pre_exposure_steps(&self) -> bool {
        self.exposed.steps[0]
    }

    /// What the newest frame at or before `completed` left, among those lit with the view's
    /// pre-exposure.
    fn exposure_told(&self, completed: u64) -> Option<ExposureTelemetryGpu> {
        self.frames
            .iter()
            .filter(|r| r.telemetry_frame.is_some_and(|f| f <= completed))
            .filter(|r| r.telemetry_exposure >= self.exposed.since)
            .max_by_key(|r| r.telemetry_frame)
            .map(|r| r.telemetry.as_slice().expect("readback memory")[0])
    }

    /// Bytes of the motion blur tiles held for the view: 0 unless its last frame had the
    /// shutter open.
    pub fn motion_blur_bytes(&self) -> u64 {
        self.motion_blur
            .as_ref()
            .map_or_default(MotionBlurTargets::bytes)
    }

    /// Bytes of the depth-of-field images and lens state held for the view: 0 unless its
    /// last frame had depth of field on.
    pub fn depth_of_field_bytes(&self) -> u64 {
        self.dof.as_ref().map_or_default(DofTargets::bytes)
    }

    /// Bytes of the glare buffers held for the view: 0 unless its last frame had glare.
    pub fn glare_bytes(&self) -> u64 {
        self.glare.as_ref().map_or_default(ViewGlare::bytes)
    }

    /// Bytes of the local exposure grid held for the view: 0 unless its last frame had local
    /// exposure.
    pub fn local_exposure_bytes(&self) -> u64 {
        self.local.as_ref().map_or_default(LocalTargets::bytes)
    }

    /// The glare chain (RGBA16F, from 1/2 or 1/4 of the extent), while the view's lens has
    /// glare: mip 0 holds what the tonemap composites, the weighted band sum or the FFT
    /// convolution.
    pub fn glare(&self) -> Option<&Texture> {
        self.glare.as_ref().map(ViewGlare::texture)
    }

    /// The blurred radiance, RGBA16F at the render extent, which RR reads as its
    /// [`color`](crate::ReconstructionInputs::color) on the guide path, while the view's depth of
    /// field runs there.
    pub fn depth_of_field_color(&self) -> Option<&Texture> {
        let color = self.dof.as_ref()?.color.as_ref()?;
        Some(color.texture())
    }

    /// The sampled view of [`Self::depth_of_field_color`].
    pub fn depth_of_field_color_index(&self) -> Option<TextureIndex> {
        Some(self.dof.as_ref()?.color.as_ref()?.sampled)
    }

    /// What lighting traces this frame's background layer from, for the view's next
    /// depth-of-field pass to fill holes with: once a pass with
    /// [`PostQuality::dof_ray_hole_fill`](crate::PostQuality::dof_ray_hole_fill) wrote the mask
    /// at `render_extent`, while `lens` has depth of field. The mask and focus are the last
    /// pass's, a frame behind.
    pub fn dof_hole_mask(
        &self,
        lens: &Lens,
        projection: Projection,
        render_extent: [u32; 2],
    ) -> Option<DofHoleMask> {
        self.dof
            .as_ref()?
            .hole_mask(lens, projection, render_extent)
    }

    /// The roots frame `frame` records with. Its slot was last used by frame
    /// `frame - frames_in_flight`, which must have completed.
    pub fn roots(&mut self, frame: u64) -> &mut OutputRoots {
        let n = self.frames.len() as u64;
        &mut self.frames[(frame % n) as usize]
    }

    /// Takes the screenshots of frames at or before `completed`, oldest first. `completed`
    /// must be a frame whose work has completed on the GPU. The view holds the newest eight that
    /// have not been taken: one more drops the oldest, with a warning in the log.
    pub fn screenshots(&mut self, completed: u64) -> Vec<Screenshot> {
        let (mut done, pending): (Vec<Capture>, _) = std::mem::take(&mut self.captures)
            .into_iter()
            .partition(|c| c.shot.frame <= completed);
        self.captures = pending;
        done.sort_by_key(|c| c.shot.frame);
        done.into_iter()
            .map(|c| {
                let floats = c.readback.as_slice().expect("readback memory");
                Screenshot {
                    rgba: floats.as_flattened().to_vec(),
                    ..c.shot
                }
            })
            .collect()
    }

    /// Readback memory for a capture of `frame`, kept until [`OutputView::screenshots`]
    /// takes it or [`MAX_SCREENSHOTS`] newer ones are there.
    fn capture(
        &mut self,
        frame: u64,
        size: [u32; 2],
        primaries: Option<Primaries>,
        display: &ResolvedDisplay,
    ) -> Result<GpuPtr<[f32; 4]>> {
        let shot = Screenshot {
            frame,
            size,
            rgba: Vec::new(),
            scene_referred: primaries.is_some(),
            primaries: primaries.unwrap_or_else(|| display.primaries()),
            paper_white_nits: display.signal_white_nits,
            hdr: display.encoding != OutputFormat::Sdr,
        };
        let [w, h] = size;
        let readback = self.device.gpu_malloc(
            MemoryKind::Readback,
            u64::from(w) * u64::from(h),
            "screenshot",
        )?;
        let ptr = readback.gpu();
        if self.captures.len() == MAX_SCREENSHOTS {
            let oldest = self.captures.remove(0).shot.frame;
            log::warn!(
                "frame {oldest}'s screenshot is dropped: {MAX_SCREENSHOTS} newer wait to be taken"
            );
        }
        self.captures.push(Capture { readback, shot });
        Ok(ptr)
    }

    /// The exposure telemetry of the newest frame at or before `completed` that ran the
    /// exposure passes. `completed` must be a frame whose work has completed on the GPU.
    pub fn telemetry(&self, completed: u64) -> Option<ExposureTelemetry> {
        let roots = self
            .frames
            .iter()
            .filter(|r| r.telemetry_frame.is_some_and(|f| f <= completed))
            .max_by_key(|r| r.telemetry_frame)?;
        let t = roots.telemetry.as_slice().expect("readback memory")[0];
        Some(ExposureTelemetry {
            frame: roots.telemetry_frame?,
            adapted_ev100: t.adapted_ev100,
            target_ev100: t.target_ev100,
            long_term_ev100: t.long_term_ev100,
            metered_ev100: (t.metered != 0).then_some(t.metered_ev100),
            pre_exposure: t.pre_exposure,
            white_point_xy: t.white_point_xy,
            white_target_xy: t.white_target_xy,
            sky: SkyTelemetry {
                dome_luminance: t.sky.dome_luminance,
                dome_xy: t.sky.dome_xy,
                directional_lux: [
                    t.sky.directional[0],
                    t.sky.directional[1],
                    t.sky.directional[2],
                ],
            },
        })
    }
}

/// Measuring the light of one view's frame before it is denoised.
#[derive(Clone, Copy, Debug)]
pub struct RelightPass {
    /// The view's pre-exposed radiance, linear Rec.2020.
    pub source: TextureIndex,
    /// The surfaces' motion, previous UV minus current UV.
    pub motion: TextureIndex,
    /// The extent of both.
    pub extent: [u32; 2],
    /// The render's view constants, for its exposure.
    pub view: GpuPtr<ViewConstants>,
    /// orr's frame id.
    pub frame: u64,
    /// The newest frame whose work has completed.
    pub completed: u64,
    /// The view shows another place than in the frame before, or was not denoised then.
    pub cut: bool,
}

/// What a denoiser read and wrote, by which metering tells the faint light it leaves in a black sky
/// from the scene's.
#[derive(Clone, Copy, Debug)]
pub struct Denoised {
    /// The pre-exposed radiance it read, at the view constants' extent, with alpha 0 where no surface
    /// is.
    pub radiance: TextureIndex,
    /// The overlay it composited, at the same extent; [`TextureIndex::NONE`] without one.
    pub overlay: TextureIndex,
    /// A copy of its output, where a [`HookPoint::SceneReferred`](crate::HookPoint::SceneReferred)
    /// hook may have drawn over that since; [`TextureIndex::NONE`] otherwise.
    pub output: TextureIndex,
}

/// Metering and adapting one view's exposure.
#[derive(Clone, Copy, Debug)]
pub struct ExposurePass<'a> {
    /// The view's pre-exposed radiance, linear Rec.2020.
    pub source: TextureIndex,
    /// The extent of [`Self::source`].
    pub extent: [u32; 2],
    /// What a denoiser made [`Self::source`] from; `None` where none ran.
    pub denoised: Option<Denoised>,
    /// The render's view constants: the exposure slots and `delta_time`. A view whose
    /// exposure state is unset, as a new one's and a camera cut's is, takes its targets for
    /// its exposure, its long-term stage and its white point on its first frame with light.
    pub view: GpuPtr<ViewConstants>,
    /// The scene's sky statistics, for multi-reference metering and telemetry; null without
    /// a scene.
    pub sky: GpuPtr<SkyStats>,
    /// orr's frame id, which the telemetry carries.
    pub frame: u64,
    /// A frame whose work has completed on the GPU, the newest known: the pass reads the
    /// view's telemetry up to it.
    pub completed: u64,
    /// The view's renders are lit with the exposure the render two before them left, not the last.
    pub delayed: bool,
    /// The view's output settings.
    pub output: &'a ViewOutput,
}

/// Building a view's hook inputs from lighting's render-resolution targets.
#[derive(Clone, Copy, Debug)]
pub struct HookInputsPass {
    /// Lighting's `rr_depth`: R32F reverse-Z at render resolution.
    pub rr_depth: TextureIndex,
    /// Lighting's `rr_motion`: RG16F previous minus current UV at render resolution.
    pub rr_motion: TextureIndex,
    /// The view's output chain, whose [`ChainImages::rr_output`] holds RR's output.
    pub chain: ChainImages,
    /// The output extent.
    pub extent: [u32; 2],
    /// The render's view constants: the render extent and jitter.
    pub view: GpuPtr<ViewConstants>,
    /// The frame's jitter in render pixels, as in the view constants.
    pub jitter: [f32; 2],
    /// orr's frame id.
    pub frame: u64,
    /// The hooks the view sets this frame; with none, the pass records nothing.
    pub hooks: Hooks,
    /// The primaries of the view's display-linear image ([`ResolvedDisplay::primaries`]).
    pub display_primaries: Primaries,
}

/// Tonemapping one image: pre-exposed linear Rec.2020 radiance in, display-linear color in
/// [`ResolvedDisplay::primaries`] (1.0 = paper white) out, at the exposure and white balance
/// the view's adapt pass wrote with the same [`OutputRoots`].
#[derive(Clone, Copy, Debug)]
pub struct TonemapPass<'a> {
    /// The radiance it reads and the display-linear image it writes.
    pub images: TonemapImages,
    /// The output extent.
    pub extent: [u32; 2],
    /// The render's view constants: the exposure slots.
    pub view: GpuPtr<ViewConstants>,
    /// The display, whose peak, paper white and primaries the tone curve maps to.
    pub display: &'a ResolvedDisplay,
    /// The view's output settings.
    pub output: &'a ViewOutput,
    /// The view's glare, composited into the exposed radiance before white balance and the
    /// grade.
    pub glare: Option<GlareComposite>,
    /// The lens's distortion and chromatic aberration, applied as the gather's sample
    /// positions; with it, the radiance is read at neighboring texels.
    pub distortion: Option<LensDistortion>,
    /// orr's frame id, for the distortion field.
    pub frame: u64,
}

/// What tonemap reads and writes, textures of [`TonemapPass::extent`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TonemapImages {
    /// Two images.
    Separate {
        /// Radiance, read at each output texel.
        source: TextureIndex,
        /// The display-linear image, RGBA16F (or wider).
        target: StorageImageIndex,
    },
    /// A chain with a [`Hooks::display_linear`] hook: tonemap reads [`ChainImages::rr_output`] and
    /// writes the display-linear image to [`ChainImages::linear`], and to `rr_output` too, as the
    /// hook's source.
    HookedChain(ChainImages),
}

impl TonemapImages {
    /// What tonemap reads and writes of `chain` in a view that sets `hooks`.
    pub fn of(chain: ChainImages, hooks: Hooks) -> Self {
        if hooks.display_linear {
            Self::HookedChain(chain)
        } else {
            Self::Separate {
                source: chain.rr_output,
                target: chain.linear_store,
            }
        }
    }
}

/// What compose reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComposeSource {
    /// Display-linear color, 1.0 = paper white, in the given primaries, which compose converts
    /// to [`ResolvedDisplay::primaries`]. Tonemap writes it in those already.
    Linear(TextureIndex, Primaries),
    /// An image already in the display's encoding: the UI-free backbuffer or an interpolated
    /// frame. Texels with no UI over them are copied unchanged.
    Encoded(TextureIndex),
    /// Black, for a frame that renders no view.
    Black,
}

/// Encoding an image for the display, with the UI layer blended over it in extended sRGB
/// Rec.709 relative to paper white: `ui + (1 - ui.a) * srgb_encode(linear)`. SDR is exactly
/// egui's gamma blending; HDR keeps the UI's SDR look at paper white.
///
/// Compose writes the UI-free backbuffer from tonemap's output ([`Self::ui`] `None`);
/// compose-UI blends the frame's UI layer over each presented image
/// ([`ComposeSource::Encoded`]), or over black for a UI-only frame.
#[derive(Clone, Copy, Debug)]
pub struct ComposePass<'a> {
    /// The image to encode.
    pub source: ComposeSource,
    /// The UI layer ([`crate::UiLayer::index`]).
    pub ui: Option<TextureIndex>,
    /// The output image, in the format of the display's
    /// [`encoding`](ResolvedDisplay::encoding).
    pub target: StorageImageIndex,
    /// The output extent.
    pub extent: [u32; 2],
    /// The display, whose encoding, paper white and primaries compose writes for.
    pub display: &'a ResolvedDisplay,
}

/// A display capture ([`ScreenshotRequest::Display`](crate::ScreenshotRequest::Display)):
/// compose's result as display-linear floats in [`ResolvedDisplay::primaries`], 1.0 = paper
/// white, holding what the display shows (each encoding's clamp, no quantization).
#[derive(Clone, Copy, Debug)]
pub struct CapturePass<'a> {
    /// Tonemap's output, or the encoded backbuffer; [`ComposeSource::Black`] for a UI-only
    /// frame.
    pub source: ComposeSource,
    /// The frame's UI layer, to include the UI.
    pub ui: Option<TextureIndex>,
    /// The output extent.
    pub extent: [u32; 2],
    /// The display the frame presents to.
    pub display: &'a ResolvedDisplay,
    /// orr's frame id, which the screenshot carries.
    pub frame: u64,
}

/// A scene-referred capture
/// ([`ScreenshotRequest::SceneReferred`](crate::ScreenshotRequest::SceneReferred)): the view's
/// pre-exposed radiance after the [`Hooks::scene_referred`] hook divided by the current
/// pre-exposure, in $\mathrm{cd/m^2}$.
#[derive(Clone, Copy, Debug)]
pub struct SceneCapturePass<'a> {
    /// Pre-exposed linear Rec.2020 radiance.
    pub source: TextureIndex,
    /// The extent of [`Self::source`].
    pub extent: [u32; 2],
    /// The render's view constants: the current exposure slot.
    pub view: GpuPtr<ViewConstants>,
    /// Converts to Rec.709.
    pub rec709: bool,
    /// The display, whose paper white the screenshot records.
    pub display: &'a ResolvedDisplay,
    /// orr's frame id, which the screenshot carries.
    pub frame: u64,
}

/// Upload memory for one compose pass's root. Recording writes it, so reuse it only once
/// the list that last recorded with it has completed: a display keeps one per presented
/// image and frame in flight.
pub struct ComposeRoot {
    upload: Allocation<compose::Root>,
}

impl ComposeRoot {
    /// Allocates the root's upload memory on `gpu`.
    pub fn new(gpu: &Device) -> Result<Self, orr_gpu::Error> {
        Ok(Self {
            upload: gpu.gpu_malloc(MemoryKind::Upload, 1, "compose root")?,
        })
    }
}

/// The compose kernel on its own, for a display's present thread.
pub(crate) struct ComposeKernel(ComputePipeline);

impl ComposeKernel {
    pub(crate) fn new(gpu: &Device) -> Result<Self> {
        let stage = ShaderStage::new(gpu, &compose::MODULE, "main", SpecData::default())?;
        Ok(Self(gpu.create_compute_pipeline(&stage, "compose")?))
    }

    pub(crate) fn record(
        &self,
        list: &mut CommandList<'_>,
        root: &mut ComposeRoot,
        pass: &ComposePass<'_>,
    ) {
        root.upload.as_mut_slice().expect("upload memory")[0] = compose::Root {
            target: pass.target,
            ..compose_root(pass.source, pass.ui, pass.extent, pass.display)
        };
        let name = match pass.source {
            ComposeSource::Linear(..) => "compose",
            _ => "compose_ui",
        };
        list.begin_pass(name, false);
        list.dispatch(&self.0, root.upload.gpu(), groups(pass.extent, 8));
        list.end_pass();
    }
}

impl OutputKernels {
    /// Output's pipelines, made by `jobs`.
    pub fn new(jobs: &PipelineJobs) -> Result<Self> {
        let pipeline = |module, entry, name| jobs.compute(module, entry, SpecData::default(), name);
        Ok(Self {
            hook_inputs: pipeline(&hook_inputs::MODULE, "main", "hook_inputs")?,
            meter: pipeline(&meter::MODULE, "main", "meter")?,
            adapt: pipeline(&adapt::MODULE, "main", "adapt")?,
            relight: pipeline(&relight::MODULE, "main", "relight")?,
            local: LocalKernels::new(jobs)?,
            motion_blur: MotionBlurKernels::new(jobs)?,
            dof: DofKernels::new(jobs)?,
            glare: GlareKernels::new(jobs)?,
            fft_glare: FftGlareKernels::new(jobs)?,
            tonemap: pipeline(&tonemap::MODULE, "main", "tonemap")?,
            tonemap_hook_source: pipeline(
                &tonemap::MODULE,
                "copy_hook_source",
                "tonemap_hook_source",
            )?,
            compose: ComposeKernel(pipeline(&compose::MODULE, "main", "compose")?),
            scene_referred: pipeline(
                &compose::MODULE,
                "scene_referred",
                "screenshot_scene_referred",
            )?,
        })
    }

    /// Records black into `targets`, images of `extent` that hold no view yet. `sdr` is a display
    /// with SDR encoding, in which black is exactly zero. Orders nothing after it.
    pub fn black(
        &self,
        list: &mut CommandList<'_>,
        view: &mut OutputView,
        frame: u64,
        targets: [StorageImageIndex; 2],
        extent: [u32; 2],
        sdr: &ResolvedDisplay,
    ) {
        let roots = view.roots(frame);
        list.begin_pass("black", false);
        for (i, target) in targets.into_iter().enumerate() {
            let root = compose::Root {
                target,
                ..compose_root(ComposeSource::Black, None, extent, sdr)
            };
            let root = roots.put(BLACK_ROOTS + i as u64 * BLACK_ROOT_STRIDE, &root);
            list.dispatch(&self.compose.0, root, groups(extent, 8));
        }
        list.end_pass();
    }

    /// Records the `hook_inputs` pass when the view sets a hook: depth and motion at output
    /// resolution into the targets of [`crate::hook_requests`] in `arena`, with a
    /// [`scene_referred`](Hooks::scene_referred) hook the copy of RR's output it reads as its
    /// source, and with `field` the field cleared to identity. Records nothing when the view
    /// sets no hook.
    /// Order the writes of lighting's targets and RR before it with a barrier;
    /// [`HookInputs::run`] orders its writes before the hooks.
    pub fn hook_inputs(
        &self,
        list: &mut CommandList<'_>,
        view: &mut OutputView,
        arena: &ViewArena,
        pass: &HookInputsPass,
        field: Option<&mut DistortionField>,
    ) -> Result<Option<HookInputs>> {
        if !pass.hooks.any() {
            return Ok(None);
        }
        let target = |name| {
            arena
                .texture(name)
                .filter(|t| t.texture().desc().extent[..2] == pass.extent)
                .ok_or_else(|| {
                    crate::Error::Gpu(orr_gpu::Error::Invalid(format!(
                        "the view's arena holds no {name} at {:?}",
                        pass.extent
                    )))
                })
        };
        let (depth, motion) = (target(HOOK_DEPTH)?, target(HOOK_MOTION)?);
        let field = field.map_or(StorageImageIndex::NONE, |f| {
            assert_eq!(
                f.extent(),
                DistortionField::extent_for(pass.extent),
                "distortion field for another extent"
            );
            f.prepare(list);
            f.mark_written(pass.frame);
            f.current_storage()
        });
        let (copy_source, copy_target) = if pass.hooks.scene_referred {
            (pass.chain.rr_output, pass.chain.linear_store)
        } else {
            (TextureIndex::NONE, StorageImageIndex::NONE)
        };
        let inputs = HookInputs {
            hooks: pass.hooks,
            display_primaries: pass.display_primaries,
            depth: depth.sampled(),
            motion: motion.sampled(),
            extent: pass.extent,
            view: pass.view,
            jitter: pass.jitter,
        };
        let root = hook_inputs::Root {
            view: pass.view,
            rr_depth: pass.rr_depth,
            rr_motion: pass.rr_motion,
            depth: depth.storage(0),
            motion: motion.storage(0),
            copy_source,
            copy_target,
            field,
            width: pass.extent[0],
            height: pass.extent[1],
            _pad: 0,
        };
        let root = view.roots(pass.frame).put(HOOK_ROOT, &root);
        list.begin_pass("hook_inputs", false);
        list.dispatch(&self.hook_inputs, root, groups(pass.extent, 8));
        list.end_pass();
        Ok(Some(inputs))
    }

    /// Records `meter` (with auto exposure, auto white balance or local exposure), `adapt`,
    /// which writes the view's next exposure slot, the white balance tonemap applies and the
    /// telemetry, and with local exposure `local_exposure`, which blurs the grid tonemap
    /// slices. Allocates the view's grid on the first frame with local exposure and frees it
    /// on the first without. Order the source's writes before it with a barrier; it ends with
    /// a barrier, so tonemap may follow directly.
    pub fn exposure(
        &self,
        list: &mut CommandList<'_>,
        view: &mut OutputView,
        pass: &ExposurePass<'_>,
    ) -> Result<()> {
        let output = pass.output;
        view.keep_exposed(pass.frame);
        let restarted = view.exposure_started == Some(pass.frame);
        let told = view.exposure_told(pass.completed);
        if let Some(t) = told {
            view.exposed.pre_exposure = Some(t.pre_exposure);
        }
        // Adapt's `step`: the frame a view starts over on sets its exposure and its pre-exposure at
        // once, before anything is read back.
        let step = restarted && matches!(output.exposure, Exposure::Auto(_));
        if restarted && !step {
            view.exposed.pre_exposure = Some(output.exposure.start().pre_exposure);
        }
        let from = view.exposed.pre_exposure;
        let chosen = match (&output.exposure, from) {
            (Exposure::Manual { ev100 }, Some(from)) => {
                stepped_pre_exposure(from, *ev100, *ev100, *ev100)
            }
            (Exposure::Manual { ev100 }, None) => Some(exposure_from_ev100(*ev100)),
            (Exposure::Auto(auto), Some(from)) => told.and_then(|t| match t.dark != 0 {
                true if t.state == STATE_UNSET => None,
                true => searched_pre_exposure(from, auto),
                false => {
                    stepped_pre_exposure(from, t.adapted_ev100, t.target_ev100, t.metered_ev100)
                }
            }),
            (Exposure::Auto(_), None) => None,
        };
        if let Some(to) = chosen {
            view.exposed.pre_exposure = Some(to);
            view.exposed.since = view.exposed.passes + 1 + u64::from(pass.delayed);
        }
        let left = step || chosen.is_some();
        view.exposed.steps = if pass.delayed {
            [view.exposed.steps[1], left]
        } else {
            [left, false]
        };
        let n = view.frames.len() as u64;
        let roots = &mut view.frames[(pass.frame % n) as usize];
        if !roots.histogram_cleared {
            let zeros = roots.upload.gpu().offset(ZEROS);
            list.copy(roots.histogram.gpu().cast(), zeros, 4 * HISTOGRAM_WORDS);
            list.barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
            roots.histogram_cleared = true;
        }
        let local = match output.local_exposure {
            None => {
                view.local = None;
                None
            }
            Some(settings) => {
                let (targets, fresh) = match &mut view.local {
                    Some(t) if t.extent == pass.extent => (&*t, false),
                    slot => (
                        &*slot.insert(LocalTargets::new(&view.device, pass.extent)?),
                        true,
                    ),
                };
                let root = roots.put(LOCAL_ROOT, &targets.root());
                if fresh {
                    self.local.clear(list, root, targets.cells);
                }
                Some((settings, targets, root))
            }
        };
        let default_meter = AutoExposure::default();
        let (mut params, meter) = match &output.exposure {
            Exposure::Manual { ev100 } => {
                let params = AdaptParams {
                    mode: 0,
                    manual_ev100: *ev100,
                    ..adapt_params(&default_meter)
                };
                let metered = output.white_balance.is_some() || local.is_some();
                (params, metered.then_some(&default_meter))
            }
            Exposure::Auto(auto) => {
                let stale = roots.compensation.as_ref().is_none_or(|(curve, range)| {
                    *curve != auto.compensation || *range != auto.range_ev100
                });
                if stale {
                    let lut = auto.compensation.bake(auto.range_ev100);
                    roots.put(COMPENSATION, &lut);
                    roots.compensation = Some((auto.compensation.clone(), auto.range_ev100));
                }
                (adapt_params(auto), Some(auto))
            }
        };
        params.step = u32::from(step);
        params.pre_exposure = chosen.unwrap_or(0.0);
        if let Some(white) = &output.white_balance {
            let weights = white.references.unwrap_or(HISTOGRAM_ONLY);
            params.white_balance = 1;
            params.white_speed = white.speed;
            params.virtual_light_nits = white.virtual_light_nits;
            params.white_histogram = weights.histogram;
            params.white_dome = weights.dome;
            params.white_directional = weights.directional;
        }
        if let Some(auto) = meter {
            let root = meter::Root {
                histogram: roots.histogram.gpu(),
                view: pass.view,
                source: pass.source,
                mask: auto.metering_mask.unwrap_or(TextureIndex::NONE),
                width: pass.extent[0],
                height: pass.extent[1],
                ev_min: params.ev_min,
                bins_per_ev: 1.0 / params.bin_ev,
                chroma: params.white_balance,
                grid_width: local.map_or_default(|(_, t, _)| t.cells[0]),
                grid: local.map_or(GpuPtr::NULL, |(_, t, _)| t.sums.gpu()),
                noisy: pass.denoised.map_or(TextureIndex::NONE, |d| d.radiance),
                overlay: pass.denoised.map_or(TextureIndex::NONE, |d| d.overlay),
                denoised: pass.denoised.map_or(TextureIndex::NONE, |d| d.output),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let root = roots.put(METER_ROOT, &root);
            list.begin_pass("meter", false);
            list.dispatch(&self.meter, root, groups(pass.extent, 16));
            list.end_pass();
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        let root = adapt::Root {
            params: roots.put(ADAPT_PARAMS, &params),
            compensation: roots.upload.gpu().offset(COMPENSATION).cast(),
            histogram: roots.histogram.gpu(),
            view: pass.view,
            sky: pass.sky,
            telemetry: roots.telemetry.gpu(),
            white_balance: roots.white_balance.gpu().cast(),
            local_pivot: local.map_or(GpuPtr::NULL, |(_, t, _)| t.pivot.gpu()),
        };
        let root = roots.put(ADAPT_ROOT, &root);
        list.begin_pass("adapt", false);
        list.dispatch(&self.adapt, root, [1, 1, 1]);
        list.end_pass();
        if let Some((_, targets, root)) = local {
            self.local.blur(list, root, targets.cells);
        }
        list.barrier(
            Stages::COMPUTE,
            Stages::COMPUTE | Stages::HOST,
            Hazards::empty(),
        );
        roots.telemetry_frame = Some(pass.frame);
        roots.telemetry_exposure = view.exposed.passes;
        view.exposed.passes += 1;
        roots.local = local.map(|(settings, targets, _)| LocalSlice {
            grid: targets.grid.gpu(),
            pivot: targets.pivot.gpu(),
            strength: settings.strength,
            ev_min: params.ev_min,
            bin_ev: params.bin_ev * HISTOGRAM_BINS as f32 / LOCAL_BINS as f32,
            cells: targets.cells,
        });
        Ok(())
    }

    /// Records the `relight` pass, which measures the light of a frame that is about to be denoised.
    /// Returns whether the denoiser's history has to start over on it: at a cut, where the
    /// [pre-exposure steps](OutputView::pre_exposure_steps), and once a frame has completed in which
    /// much of the view's light changed at once. Record it on every frame that is denoised, in the
    /// denoiser's list, and order the writes of the source and the motion before it with a barrier.
    pub fn relight(
        &self,
        list: &mut CommandList<'_>,
        view: &mut OutputView,
        pass: &RelightPass,
    ) -> bool {
        while let Some(done) = (view.frames.iter_mut())
            .filter(|r| r.tiles_frame.is_some_and(|f| f <= pass.completed))
            .min_by_key(|r| r.tiles_frame)
        {
            let frame = done.tiles_frame.take().expect("filtered");
            let light = &done.tiles.as_slice().expect("readback memory")[0];
            view.relight.take(frame, light);
        }
        if pass.cut {
            view.relight.begin(pass.frame);
        }
        let restarts = pass.cut || view.pre_exposure_steps() || view.relight.due;
        if restarts {
            view.relight.restarted(pass.frame);
        }
        let [cut_before, cut] = view.relight.cuts();
        let roots = view.roots(pass.frame);
        let root = relight::Root {
            tiles: roots.tiles.gpu(),
            view: pass.view,
            source: pass.source,
            motion: pass.motion,
            width: pass.extent[0],
            height: pass.extent[1],
            cut,
            cut_before,
            _pad0: 0,
            _pad1: 0,
        };
        let root = roots.put(RELIGHT_ROOT, &root);
        list.begin_pass("relight", false);
        list.dispatch(&self.relight, root, [TILES_X, TILES_Y, 1]);
        list.end_pass();
        list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
        roots.tiles_frame = Some(pass.frame);
        restarts
    }

    /// Records the `motion_blur` pass when the shutter is open and the frame is no camera cut:
    /// it blurs `chain.rr_output` into `chain.linear` and swaps `chain`, so the blurred
    /// radiance is `chain.rr_output` again; returns whether it recorded. Allocates the
    /// view's tiles on the first frame with the shutter open and frees them on the first
    /// with it shut. Order the writes of lighting's targets and of the source before it
    /// with a barrier; it ends with a barrier, so tonemap may follow directly.
    pub fn motion_blur(
        &self,
        list: &mut CommandList<'_>,
        view: &mut OutputView,
        pass: &MotionBlurPass<'_>,
        chain: &mut ChainImages,
    ) -> Result<bool> {
        if pass.shutter <= 0.0 {
            view.motion_blur = None;
            return Ok(false);
        }
        let turns = pass.turns != TextureIndex::NONE;
        if view
            .motion_blur
            .as_ref()
            .is_none_or(|t| t.extent() != pass.extent || t.turns() != turns)
        {
            view.motion_blur = Some(MotionBlurTargets::new(&view.device, pass.extent, turns)?);
        }
        if pass.camera_cut {
            return Ok(false);
        }
        let targets = view.motion_blur.as_mut().expect("motion blur tiles");
        if std::mem::take(&mut targets.fresh) {
            targets.discard(list);
        }
        let root = MotionBlurKernels::root(targets, pass, chain);
        let root = view.roots(pass.frame).put(MOTION_BLUR_ROOT, &root);
        self.motion_blur.record(list, root, pass.extent, turns);
        *chain = chain.swapped();
        Ok(true)
    }

    /// Records the `depth_of_field` pass of [`DofPath::AfterRr`] when the lens has depth of
    /// field: it blurs `chain.rr_output` into `chain.linear` and swaps `chain`; returns whether
    /// it recorded. Allocates the view's images on the first such frame and frees them on the
    /// first with depth of field off. Record it after the frame's exposure pass, whose adapted
    /// exposure its highlights are measured at. Order the writes of lighting's targets and of
    /// the source before it with a barrier; it ends with a barrier, so tonemap may follow
    /// directly.
    pub fn depth_of_field(
        &self,
        list: &mut CommandList<'_>,
        view: &mut OutputView,
        pass: &DepthOfFieldPass<'_>,
        chain: &mut ChainImages,
    ) -> Result<bool> {
        let Some(dof) = self.dof_targets(list, view, pass, DofPath::AfterRr)? else {
            return Ok(false);
        };
        let targets = view.dof.as_mut().expect("dof targets");
        let root = self.dof.root(
            targets,
            pass,
            &dof,
            chain.rr_output,
            chain.linear_store,
            None,
        );
        let root = view.roots(pass.frame).put(DOF_ROOT, &root);
        let targets = view.dof.as_ref().expect("dof targets");
        self.dof
            .record(list, "depth_of_field", targets, root, pass.extent);
        *chain = chain.swapped();
        Ok(true)
    }

    /// Records the `depth_of_field_guide` pass of [`DofPath::Guide`] when the lens has depth of
    /// field, in place of [`OutputKernels::depth_of_field`]: it blurs `radiance` (lighting's, at
    /// the render extent) into [`OutputView::depth_of_field_color`] and writes the change of
    /// luminance, $(r + 2g + b) / 4$, into `guide` (R16F at the same extent), both for RR;
    /// returns whether it recorded. It runs before the frame's exposure pass and measures its
    /// highlights at the last frame's adapted exposure. Allocation and barriers are as for
    /// [`OutputKernels::depth_of_field`].
    pub fn depth_of_field_guide(
        &self,
        list: &mut CommandList<'_>,
        view: &mut OutputView,
        pass: &DepthOfFieldPass<'_>,
        radiance: TextureIndex,
        guide: StorageImageIndex,
    ) -> Result<bool> {
        let Some(dof) = self.dof_targets(list, view, pass, DofPath::Guide)? else {
            return Ok(false);
        };
        let targets = view.dof.as_mut().expect("dof targets");
        let color = targets.color.as_ref().expect("guide path color").storage;
        let root = self
            .dof
            .root(targets, pass, &dof, radiance, color, Some(guide));
        let root = view.roots(pass.frame).put(DOF_ROOT, &root);
        let targets = view.dof.as_ref().expect("dof targets");
        self.dof
            .record(list, "depth_of_field_guide", targets, root, pass.extent);
        Ok(true)
    }

    /// The lens's depth of field, with the view's images for `path` allocated and, when new,
    /// discarded.
    fn dof_targets(
        &self,
        list: &mut CommandList<'_>,
        view: &mut OutputView,
        pass: &DepthOfFieldPass<'_>,
        path: DofPath,
    ) -> Result<Option<DepthOfField>> {
        let Some(dof) = pass.depth_of_field else {
            view.dof = None;
            return Ok(None);
        };
        let accumulated = pass.accumulated && path == DofPath::AfterRr;
        let fits = |t: &DofTargets| t.fits(pass.extent, path, accumulated);
        if !view.dof.as_ref().is_some_and(fits) {
            view.dof = Some(DofTargets::new(
                &view.device,
                pass.extent,
                path,
                accumulated,
            )?);
        }
        let targets = view.dof.as_mut().expect("dof targets");
        let holes = pass.output.post.dof_ray_hole_fill;
        targets.set_holes(&view.device, holes, pass.render_extent)?;
        targets.discard_fresh(list);
        Ok(Some(dof))
    }

    /// Records the `glare` pass when the lens has glare: with [`GlareMethod::Bands`] the band
    /// pyramid of the light in `pass.source` past glare's knee, at the adapted exposure and this
    /// frame's band weights, with [`GlareMethod::Fft`] its FFT convolution with the PSF; the
    /// tonemap composites either from the returned [`GlareComposite`]. Allocates the view's buffers
    /// on the first frame with glare by a method and frees them on the first without, which records
    /// nothing; an extent too small for two pyramid levels, or for the FFT's smallest kernel or too
    /// large for its transforms, records nothing either. Order the source's and the adapt pass's
    /// writes before it with a barrier; it ends with a barrier, so tonemap may follow directly.
    pub fn glare(
        &self,
        list: &mut CommandList<'_>,
        view: &mut OutputView,
        pass: &GlarePass<'_>,
    ) -> Result<Option<GlareComposite>> {
        let first_level = pass.output.post.glare_first_level.clamp(1, 2);
        let Some(glare) = pass.glare else {
            view.glare = None;
            return Ok(None);
        };
        let n = view.frames.len() as u64;
        match pass.output.post.glare {
            GlareMethod::Bands => {
                if levels(pass.extent, first_level).len() < 2 {
                    view.glare = None;
                    return Ok(None);
                }
                if !matches!(&view.glare, Some(ViewGlare::Bands(t)) if t.fits(pass.extent, first_level))
                {
                    view.glare = None;
                    let t = GlareTargets::new(&view.device, pass.extent, first_level)?;
                    view.glare = Some(ViewGlare::Bands(Box::new(t)));
                }
                let Some(ViewGlare::Bands(targets)) = &mut view.glare else {
                    unreachable!()
                };
                if std::mem::take(&mut targets.fresh) {
                    list.discard(targets.texture());
                }
                let roots = self.glare.roots(targets, pass, glare);
                let frame = &mut view.frames[(pass.frame % n) as usize];
                let at: Vec<_> = roots
                    .iter()
                    .enumerate()
                    .map(|(i, r)| frame.put(GLARE_ROOTS + i as u64 * GLARE_ROOT_STRIDE, r))
                    .collect();
                self.glare.record(list, targets, &at);
                Ok(Some(targets.composite()))
            }
            GlareMethod::Fft => {
                let Some(layout) = FftLayout::new(pass.extent, first_level) else {
                    view.glare = None;
                    return Ok(None);
                };
                if !matches!(&view.glare, Some(ViewGlare::Fft(t)) if t.layout == layout) {
                    view.glare = None;
                    let t = FftGlareTargets::new(&view.device, layout)?;
                    view.glare = Some(ViewGlare::Fft(Box::new(t)));
                }
                let Some(ViewGlare::Fft(targets)) = &mut view.glare else {
                    unreachable!()
                };
                let fresh = std::mem::take(&mut targets.fresh);
                if fresh {
                    list.discard(targets.texture());
                }
                let root = self.fft_glare.root(targets, pass, glare, fresh);
                let frame = &mut view.frames[(pass.frame % n) as usize];
                let at = frame.put(GLARE_ROOTS, &root);
                self.fft_glare.record(list, targets, at);
                Ok(Some(targets.composite()))
            }
        }
    }

    /// Records the tonemap pass, with the local exposure the exposure pass recorded with the
    /// same `roots`. With lens distortion and `field`, it composes the lens's map
    /// into the field after any stage that wrote it this frame
    /// ([`hook_inputs`](Self::hook_inputs), a [`scene_referred`](Hooks::scene_referred) hook);
    /// frame generation reads the result. Order its source's, the
    /// field's and the adapt pass's writes before it with a barrier.
    pub fn tonemap(
        &self,
        list: &mut CommandList<'_>,
        roots: &mut OutputRoots,
        pass: &TonemapPass<'_>,
        field: Option<&mut DistortionField>,
    ) {
        let d = pass.display;
        let o = pass.output;
        let lens = o.lens_distortion(pass.distortion);
        let row = |r: [f32; 3]| [r[0], r[1], r[2], 0.0];
        // DEBUG_* in tonemap.slang.
        let (debug, pattern) = match o.debug {
            OutputDebug::None => (0, None),
            OutputDebug::Linear => (1, None),
            OutputDebug::Pattern(p) => (2, Some(p.levels(d))),
            OutputDebug::ExposureHeatmap => (3, None),
        };
        let constants = TonemapConstants {
            curve: Gt7Curve::new(&o.gt7, d.peak_nits, d.paper_white_nits),
            grade_r: row(o.grade.matrix[0]),
            grade_g: row(o.grade.matrix[1]),
            grade_b: row(o.grade.matrix[2]),
            grade_scale: o.grade.exposure_ev.exp2(),
            encoding: encoding_id(d.encoding),
            debug,
            pattern_patch: pattern.map_or_default(|p| p.patch),
            pattern_surround: pattern.map_or_default(|p| p.surround),
            white_balance: u32::from(o.white_balance.is_some()),
            distortion: u32::from(lens.is_some()),
            k1: lens.map_or_default(|l| l.k1),
            k2: lens.map_or_default(|l| l.k2),
            chromatic_aberration: lens.map_or_default(|l| l.chromatic_aberration),
            distortion_scale: lens.map_or(1.0, |l| distortion_scale(&l, pass.extent)),
            local_strength: roots.local.map_or_default(|l| l.strength),
            local_ev_min: roots.local.map_or_default(|l| l.ev_min),
            local_bin_ev: roots.local.map_or(1.0, |l| l.bin_ev),
            local_width: roots.local.map_or_default(|l| l.cells[0]),
            local_height: roots.local.map_or_default(|l| l.cells[1]),
        };
        let grade_curves = if o.grade.curves.iter().all(GradeCurve::is_identity) {
            GpuPtr::NULL
        } else {
            let baked: [[f32; GRADE_CURVE_FLOATS]; 3] =
                o.grade.curves.each_ref().map(GradeCurve::bake);
            roots.put(GRADE_CURVES, &baked)
        };
        let (field, field_source) = match (lens, field) {
            (Some(_), Some(f)) => {
                assert_eq!(
                    f.extent(),
                    DistortionField::extent_for(pass.extent),
                    "distortion field for another extent"
                );
                f.compose_next(list, pass.frame)
            }
            _ => (StorageImageIndex::NONE, TextureIndex::NONE),
        };
        let (source, source_store, target, target_store) = match pass.images {
            TonemapImages::Separate { source, target } => {
                (source, StorageImageIndex::NONE, TextureIndex::NONE, target)
            }
            TonemapImages::HookedChain(c) => {
                (c.rr_output, c.rr_output_store, c.linear, c.linear_store)
            }
        };
        let root = tonemap::Root {
            constants: roots.put(TONEMAP_CONSTANTS, &constants),
            view: pass.view,
            white_balance: roots.white_balance.gpu().cast(),
            glare_weights: pass.glare.map_or(GpuPtr::NULL, |g| g.weights),
            local_grid: roots.local.map_or(GpuPtr::NULL, |l| l.grid),
            local_pivot: roots.local.map_or(GpuPtr::NULL, |l| l.pivot),
            grade_curves: grade_curves.cast(),
            source,
            source_store,
            target,
            target_store,
            glare: pass.glare.map_or(TextureIndex::NONE, |g| g.chain),
            linear: self.glare.linear,
            field,
            field_source,
            width: pass.extent[0],
            height: pass.extent[1],
        };
        let root = roots.put(TONEMAP_ROOT, &root);
        list.begin_pass("tonemap", false);
        list.dispatch(&self.tonemap, root, groups(pass.extent, 8));
        list.end_pass();
        if lens.is_some() && matches!(pass.images, TonemapImages::HookedChain(_)) {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            list.begin_pass("tonemap_hook_source", false);
            list.dispatch(&self.tonemap_hook_source, root, groups(pass.extent, 8));
            list.end_pass();
        }
    }

    /// Records a compose pass, named `compose`, or `compose_ui` when it blends a UI layer
    /// over an encoded or black image. Order the writes of its source and UI layer before it
    /// with a barrier.
    pub fn compose(
        &self,
        list: &mut CommandList<'_>,
        root: &mut ComposeRoot,
        pass: &ComposePass<'_>,
    ) {
        self.compose.record(list, root, pass);
    }

    /// Records a display capture into readback memory the view holds until
    /// [`OutputView::screenshots`] takes it. Order the writes of its source and UI layer
    /// before it with a barrier; it ends with a barrier to the host.
    pub fn capture(
        &self,
        list: &mut CommandList<'_>,
        view: &mut OutputView,
        pass: &CapturePass<'_>,
    ) -> Result<()> {
        let capture = view.capture(pass.frame, pass.extent, None, pass.display)?;
        let root = compose::Root {
            capture,
            ..compose_root(pass.source, pass.ui, pass.extent, pass.display)
        };
        let root = view.roots(pass.frame).put(CAPTURE_ROOT, &root);
        list.begin_pass("screenshot", false);
        list.dispatch(&self.compose.0, root, groups(pass.extent, 8));
        list.end_pass();
        list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
        Ok(())
    }

    /// Records a scene-referred capture into readback memory the view holds until
    /// [`OutputView::screenshots`] takes it. Order the writes of its source before it with a
    /// barrier; it ends with a barrier to the host.
    pub fn capture_scene_referred(
        &self,
        list: &mut CommandList<'_>,
        view: &mut OutputView,
        pass: &SceneCapturePass<'_>,
    ) -> Result<()> {
        let primaries = if pass.rec709 {
            Primaries::Rec709
        } else {
            Primaries::Rec2020
        };
        let capture = view.capture(pass.frame, pass.extent, Some(primaries), pass.display)?;
        let root = compose::Root {
            capture,
            view: pass.view,
            source: pass.source,
            rec709: u32::from(pass.rec709),
            ..compose_root(ComposeSource::Black, None, pass.extent, pass.display)
        };
        let root = view.roots(pass.frame).put(SCENE_CAPTURE_ROOT, &root);
        list.begin_pass("screenshot_scene_referred", false);
        list.dispatch(&self.scene_referred, root, groups(pass.extent, 8));
        list.end_pass();
        list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
        Ok(())
    }
}

/// The compose root for `source` and `ui` on `display`, writing no image and no capture.
fn compose_root(
    source: ComposeSource,
    ui: Option<TextureIndex>,
    extent: [u32; 2],
    display: &ResolvedDisplay,
) -> compose::Root {
    // SOURCE_* in compose.slang.
    let (source, source_kind, primaries) = match source {
        ComposeSource::Linear(t, p) => (t, 0, p),
        ComposeSource::Encoded(t) => (t, 1, display.primaries()),
        ComposeSource::Black => (TextureIndex::NONE, 2, display.primaries()),
    };
    compose::Root {
        capture: GpuPtr::NULL,
        view: GpuPtr::NULL,
        source,
        ui: ui.unwrap_or(TextureIndex::NONE),
        target: StorageImageIndex::NONE,
        width: extent[0],
        height: extent[1],
        source_kind,
        encoding: encoding_id(display.encoding),
        signal_white_nits: display.signal_white_nits,
        rec709: 0,
        source_primaries: u32::from(primaries.id()),
        _pad0: 0,
        _pad1: 0,
    }
}

/// `ENCODING_*` of `format` in display.slang.
fn encoding_id(format: OutputFormat) -> u32 {
    match format {
        OutputFormat::Sdr => 0,
        OutputFormat::Hdr10Pq => 1,
        OutputFormat::ScRgb => 2,
    }
}

const HISTOGRAM_ONLY: MeterWeights = MeterWeights {
    histogram: 1.0,
    dome: 0.0,
    directional: 0.0,
};

/// The pre-exposure a view adapting from `adapted_ev100` to `target_ev100` steps to, from `from`, if
/// it does, in a scene metered at `metered_ev100`. It does once both are off by more than
/// [`PRE_EXPOSURE_BAND`] to one side: a glance at something bright moves the target alone. And it
/// does where `from` is so far above the adapted exposure, as after a search for light, that RGBA16F
/// clips what the view shows bright. It steps toward the target, which takes the fewest steps, but no
/// further from the adapted exposure than the band, unless metering a much darker scene takes it.
fn stepped_pre_exposure(
    from: f32,
    adapted_ev100: f32,
    target_ev100: f32,
    metered_ev100: f32,
) -> Option<f32> {
    let adapted = exposure_from_ev100(adapted_ev100);
    // Stops above the adapted exposure.
    let now = (from / adapted).log2();
    let target = adapted_ev100 - target_ev100;
    let lowest = adapted_ev100 - metered_ev100 - METERED_STOPS;
    let highest = PRE_EXPOSURE_BAND.max(lowest);
    let to = target.clamp(-PRE_EXPOSURE_BAND, highest).max(lowest);
    let (above, below) = (now.min(now - target), now.max(now - target));
    let too_high = above > PRE_EXPOSURE_BAND && now > to + PRE_EXPOSURE_BAND;
    let clips = now > highest + PRE_EXPOSURE_BAND;
    let too_low = below < -PRE_EXPOSURE_BAND;
    (too_high || clips || too_low).then(|| adapted * to.exp2())
}

/// The pre-exposure an adapting view with nothing to meter looks for light at, from `from`:
/// no higher than the exposure that keys the bottom of the meter's range, where the search ends.
fn searched_pre_exposure(from: f32, auto: &AutoExposure) -> Option<f32> {
    let lowest = auto.range_ev100.start;
    let ev100 = keyed_ev100(lowest, auto.compensation.stops(lowest))
        .clamp(auto.clamp_ev100.start, auto.clamp_ev100.last);
    let to = exposure_from_ev100(ev100).min(from * SEARCH_STOPS.exp2());
    (to > from).then_some(to)
}

fn adapt_params(auto: &AutoExposure) -> AdaptParams {
    let range = auto.range_ev100;
    let weights = auto.references.unwrap_or(HISTOGRAM_ONLY);
    let long = auto.physiological.unwrap_or_default();
    AdaptParams {
        mode: 1,
        manual_ev100: 0.0,
        physiological: u32::from(auto.physiological.is_some()),
        ev_min: range.start,
        bin_ev: (range.last - range.start) / HISTOGRAM_BINS as f32,
        filter_low: auto.filter.start,
        filter_high: auto.filter.last,
        clamp_min: auto.clamp_ev100.start,
        clamp_max: auto.clamp_ev100.last,
        speed_brighten: auto.speed_brighten,
        speed_darken: auto.speed_darken,
        exponential_ev: auto.exponential_ev,
        weight_histogram: weights.histogram,
        weight_dome: weights.dome,
        weight_directional: weights.directional,
        long_speed_brighten: long.speed_brighten,
        long_speed_darken: long.speed_darken,
        bound_brighten: long.bound_brighten,
        bound_darken: long.bound_darken,
        ..bytemuck::Zeroable::zeroed()
    }
}

/// The scale on green's sample radius that keeps every tap of `lens` inside an image of
/// `extent`: one over the largest radial factor $1 + k_1 u + k_2 u^2$ on the image's border
/// (u the squared radius in half-diagonals, from the long edges' midpoints to the corners)
/// times the wider of the red and blue scales. The edge then samples the source's edge. It
/// assumes the radius maps monotonically.
fn distortion_scale(lens: &LensDistortion, extent: [u32; 2]) -> f32 {
    let [w, h] = extent.map(f64::from);
    let u0 = w.min(h).powi(2) / (w * w + h * h);
    let (k1, k2) = (f64::from(lens.k1), f64::from(lens.k2));
    let factor = |u: f64| 1.0 + k1 * u + k2 * u * u;
    let mut largest = factor(u0).max(factor(1.0));
    if k2 != 0.0 {
        let vertex = -k1 / (2.0 * k2);
        if (u0..1.0).contains(&vertex) {
            largest = largest.max(factor(vertex));
        }
    }
    debug_assert!(largest > 0.0, "lens distortion folds the image: {lens:?}");
    let spread = 1.0 + f64::from(lens.chromatic_aberration).abs();
    (1.0 / (largest * spread)) as f32
}

/// `size` x `size` workgroups covering `extent`.
pub(crate) fn groups(extent: [u32; 2], size: u32) -> [u32; 3] {
    [extent[0].div_ceil(size), extent[1].div_ceil(size), 1]
}
