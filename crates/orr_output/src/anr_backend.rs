//! ANR as the backend of ray reconstruction, temporal upscaling and frame generation.

use orr_anr::{
    AnrSdk, FgCamera, FgInputs, FrameGeneration, RayReconstruction, RrInputs, SrInputs,
    SuperResolution,
};
use orr_gpu::{
    CommandList, ComputePipeline, Device, Format, Hazards, ImageSlots, ShaderStage, SpecData,
    Stages, Texture, ViewDesc,
};
use orr_math::jitter::{jitter, jitter_phases, mip_bias};
use orr_math::{DMat4, Vec3};

use crate::anchor::HistoryAnchor;
use crate::frame_generation::{FAR_M, previous_clip_from_clip};
use crate::hooks::Image;
use crate::modes::{nearest_mode, quality_render};
use crate::passes::groups;
use crate::shaders::{overlay, warp_guides};
use crate::{
    Error, FrameGenerationBackend, FrameGenerationFeature, FrameGenerationInputs,
    InterpolationCheck, ReconstructionBackend, ReconstructionFeature, ReconstructionInputs,
    ReconstructionMode, ReconstructionSupport, Result, UpscaleBackend, UpscaleFeature,
    UpscaleInputs, UpscaleQuality,
};

/// ANR's effects on one device, as a [`ReconstructionBackend`], an [`UpscaleBackend`] and a
/// [`FrameGenerationBackend`].
#[derive(Clone)]
pub struct Anr {
    sdk: AnrSdk,
    device: Device,
}

impl Anr {
    /// Initializes ANR on `device`, which runs its fastest kernels when made with
    /// [`AnrSdk::device_hooks`].
    pub fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            sdk: AnrSdk::new(device)?,
            device: device.clone(),
        })
    }

    fn denoiser(
        &self,
        render: [u32; 2],
        output: [u32; 2],
        mode: ReconstructionMode,
    ) -> Result<Box<dyn ReconstructionFeature>> {
        let device = &self.device;
        let stage = ShaderStage::new(device, &overlay::MODULE, "main", SpecData::default())?;
        Ok(Box::new(Denoiser {
            feature: RayReconstruction::new(&self.sdk, render, output)?,
            mode,
            phases: jitter_phases(render, output),
            anchor: HistoryAnchor::default(),
            device: device.clone(),
            overlay: device.create_compute_pipeline(&stage, "overlay")?,
        }))
    }

    fn temporal(
        &self,
        render: [u32; 2],
        output: [u32; 2],
        mode: ReconstructionMode,
    ) -> Result<Box<dyn UpscaleFeature>> {
        Ok(Box::new(Upscaler {
            feature: SuperResolution::new(&self.sdk, render, output)?,
            mode,
            phases: jitter_phases(render, output),
        }))
    }
}

/// The smallest render width and height ANR takes.
const MIN_RENDER: u32 = 64;

/// What an effect offers that upscales by up to `scale`.
fn scale_support(scale: Option<f32>) -> ReconstructionSupport {
    ReconstructionSupport {
        available: scale.is_some(),
        dlaa: scale.is_some(),
        // Of three times the render size, the most of any mode.
        min_output: [3 * MIN_RENDER; 2],
        scale: scale.map(|most| [1.0, most]),
    }
}

impl ReconstructionBackend for Anr {
    fn support(&self) -> ReconstructionSupport {
        scale_support(self.sdk.support().rr)
    }

    fn feature(
        &self,
        output: [u32; 2],
        quality: UpscaleQuality,
    ) -> Result<Box<dyn ReconstructionFeature>> {
        let (render, mode) = quality_render(output, quality);
        self.denoiser(render, output, ReconstructionMode::Upscale(mode))
    }

    fn feature_at(
        &self,
        render: [u32; 2],
        output: [u32; 2],
    ) -> Result<Box<dyn ReconstructionFeature>> {
        let mode = nearest_mode(render, output);
        self.denoiser(render, output, ReconstructionMode::Upscale(mode))
    }

    fn dlaa(&self, output: [u32; 2]) -> Result<Box<dyn ReconstructionFeature>> {
        self.denoiser(output, output, ReconstructionMode::Dlaa)
    }
}

struct Denoiser {
    feature: RayReconstruction,
    mode: ReconstructionMode,
    phases: u32,
    anchor: HistoryAnchor,
    device: Device,
    overlay: ComputePipeline,
}

impl Denoiser {
    /// Lays `transparency` over the radiance ANR wrote to `radiance`.
    fn lay_over(
        &self,
        list: &mut CommandList<'_>,
        transparency: &Texture,
        radiance: &Texture,
        jitter: [f32; 2],
    ) -> Result<()> {
        // Dropping the views at the end frees their slots once this list has run.
        let mut slots = ImageSlots::new(&self.device);
        let view = ViewDesc::default();
        let [render_width, render_height] = self.feature.render_size();
        let [output_width, output_height] = self.feature.output_size();
        let [jitter_x, jitter_y] = jitter;
        let root = overlay::Root {
            overlay: slots.sampled(transparency, &view)?,
            radiance: slots.storage(radiance, &view)?,
            render_width,
            render_height,
            output_width,
            output_height,
            jitter_x,
            jitter_y,
        };
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        let groups = groups([output_width, output_height], 8);
        list.dispatch_inline(&self.overlay, &root, groups);
        Ok(())
    }
}

impl ReconstructionFeature for Denoiser {
    fn mode(&self) -> ReconstructionMode {
        self.mode
    }

    fn render_size(&self) -> [u32; 2] {
        self.feature.render_size()
    }

    fn output_size(&self) -> [u32; 2] {
        self.feature.output_size()
    }

    fn jitter(&self, frame: u64) -> [f32; 2] {
        jitter(frame, self.phases)
    }

    fn mip_bias(&self) -> f32 {
        mip_bias(self.feature.render_size(), self.feature.output_size())
    }

    fn record(
        &mut self,
        list: &mut CommandList<'_>,
        inputs: &ReconstructionInputs<'_>,
    ) -> Result<()> {
        let view = inputs.view;
        let view_from_world = self.anchor.view_from_world(view, inputs.reset);
        let clip_from_view = view.projection.clip_from_view(view.output_extent);
        let jitter = view.jitter.to_array();
        self.feature.record(
            list,
            &RrInputs {
                color: inputs.color,
                depth: inputs.depth,
                motion: inputs.motion,
                diffuse_albedo: inputs.diffuse_albedo,
                specular_albedo: inputs.specular_albedo,
                normal_roughness: inputs.normal_roughness,
                specular_motion: inputs.specular_motion,
                output: inputs.output,
                view_from_world: view_from_world.as_mat4().to_cols_array_2d(),
                clip_from_view: clip_from_view.to_cols_array_2d(),
                near: view.projection.near(),
                jitter,
                reset: inputs.reset,
            },
        )?;
        match inputs.transparency {
            Some(transparency) => self.lay_over(list, transparency, inputs.output, jitter),
            None => Ok(()),
        }
    }
}

impl UpscaleBackend for Anr {
    fn upscale_support(&self) -> ReconstructionSupport {
        scale_support(self.sdk.support().sr)
    }

    fn upscaler(
        &self,
        output: [u32; 2],
        quality: UpscaleQuality,
    ) -> Result<Box<dyn UpscaleFeature>> {
        let (render, mode) = quality_render(output, quality);
        self.temporal(render, output, ReconstructionMode::Upscale(mode))
    }

    fn upscaler_at(&self, render: [u32; 2], output: [u32; 2]) -> Result<Box<dyn UpscaleFeature>> {
        let mode = nearest_mode(render, output);
        self.temporal(render, output, ReconstructionMode::Upscale(mode))
    }

    fn antialiaser(&self, output: [u32; 2]) -> Result<Box<dyn UpscaleFeature>> {
        self.temporal(output, output, ReconstructionMode::Dlaa)
    }
}

struct Upscaler {
    feature: SuperResolution,
    mode: ReconstructionMode,
    phases: u32,
}

impl UpscaleFeature for Upscaler {
    fn mode(&self) -> ReconstructionMode {
        self.mode
    }

    fn render_size(&self) -> [u32; 2] {
        self.feature.render_size()
    }

    fn output_size(&self) -> [u32; 2] {
        self.feature.output_size()
    }

    fn jitter(&self, frame: u64) -> [f32; 2] {
        jitter(frame, self.phases)
    }

    fn mip_bias(&self) -> f32 {
        mip_bias(self.feature.render_size(), self.feature.output_size())
    }

    fn record(&mut self, list: &mut CommandList<'_>, inputs: &UpscaleInputs<'_>) -> Result<()> {
        let inputs = SrInputs {
            color: inputs.color,
            depth: inputs.depth,
            motion: inputs.motion,
            exposure: inputs.exposure,
            pre_exposure: inputs.pre_exposure,
            near: inputs.near,
            output: inputs.output,
            jitter: inputs.jitter,
            reset: inputs.reset,
        };
        Ok(self.feature.record(list, &inputs)?)
    }
}

impl FrameGenerationBackend for Anr {
    fn max_generated(&self, gpu: &Device, _low_latency: bool) -> Result<u32> {
        let caps = gpu.caps();
        match self.sdk.support().max_generated {
            0 => Err(Error::FrameGenerationUnavailable("ANR frame generation")),
            _ if !caps.present_wait || !caps.present_metering => Err(
                Error::FrameGenerationUnavailable("present ids and present metering"),
            ),
            most => Ok(most),
        }
    }

    fn feature(&self, backbuffer: &Texture, hdr: bool) -> Result<Box<dyn FrameGenerationFeature>> {
        let device = &self.device;
        let stage = ShaderStage::new(device, &warp_guides::MODULE, "main", SpecData::default())?;
        Ok(Box::new(Generator {
            feature: FrameGeneration::new(&self.sdk, backbuffer, hdr)?,
            device: device.clone(),
            warp: device.create_compute_pipeline(&stage, "warp guides")?,
            warped: None,
        }))
    }

    fn interpolation_check(&self) -> Option<InterpolationCheck> {
        Some(FrameGeneration::interpolation_disabled)
    }
}

struct Generator {
    feature: FrameGeneration,
    device: Device,
    warp: ComputePipeline,
    /// The depth and the motion that a distorted backbuffer shows, and their extent.
    warped: Option<([Image; 2], [u32; 2])>,
}

impl Generator {
    /// Fills [`Self::warped`] from `inputs` as their backbuffer shows them, warped by `field`.
    fn warp(
        &mut self,
        list: &mut CommandList<'_>,
        inputs: &FrameGenerationInputs<'_>,
        field: &Texture,
    ) -> Result<()> {
        let [width, height, _] = inputs.depth.desc().extent;
        let extent = [width, height];
        if self.warped.as_ref().is_none_or(|(_, e)| *e != extent) {
            let image = |format, name| Image::new(&self.device, format, extent, name);
            let images = [
                image(Format::R32Float, "warped depth")?,
                image(Format::Rg16Float, "warped motion")?,
            ];
            for image in &images {
                list.discard(image.texture());
            }
            self.warped = Some((images, extent));
        }
        let ([depth, motion], _) = self.warped.as_ref().expect("made above");
        // Dropping the views at the end frees their slots once this list has run.
        let mut slots = ImageSlots::new(&self.device);
        let view = ViewDesc::default();
        let root = warp_guides::Root {
            field: slots.sampled(field, &view)?,
            depth: slots.sampled(inputs.depth, &view)?,
            motion: slots.sampled(inputs.motion, &view)?,
            warped_depth: depth.storage,
            warped_motion: motion.storage,
            width,
            height,
            _pad: 0,
        };
        list.dispatch_inline(&self.warp, &root, groups(extent, 8));
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        Ok(())
    }
}

impl FrameGenerationFeature for Generator {
    fn record(
        &mut self,
        list: &mut CommandList<'_>,
        inputs: &FrameGenerationInputs<'_>,
    ) -> Result<()> {
        let camera = &inputs.camera;
        let reprojection = previous_clip_from_clip(camera, &inputs.previous_camera);
        let cols = |m: DMat4| m.as_mat4().to_cols_array_2d();
        let axis = |v: Vec3| (camera.rotation * v).to_array();
        let camera = FgCamera {
            previous_clip_from_clip: cols(reprojection),
            clip_from_previous_clip: cols(reprojection.inverse()),
            right: axis(Vec3::X),
            up: axis(Vec3::Y),
            forward: axis(Vec3::NEG_Z),
            near: camera.projection.near(),
            far: FAR_M,
        };
        if let Some(field) = inputs.distortion {
            self.warp(list, inputs, field)?;
        }
        let (depth, motion) = match &self.warped {
            Some(([depth, motion], _)) if inputs.distortion.is_some() => {
                (depth.texture(), motion.texture())
            }
            _ => (inputs.depth, inputs.motion),
        };
        let count = inputs.outputs.len() as u32;
        for (index, interpolated) in (1..).zip(inputs.outputs) {
            let fg = FgInputs {
                backbuffer: inputs.backbuffer,
                depth,
                motion,
                interpolated,
                // Every image of the frame writes the same answer.
                disable_interpolation: inputs.disable_interpolation.filter(|_| index == 1),
                camera,
                jitter: inputs.jitter,
                reset: inputs.reset,
                frame_id: inputs.frame_id,
            };
            self.feature.record(list, &fg, index, count)?;
        }
        Ok(())
    }
}
