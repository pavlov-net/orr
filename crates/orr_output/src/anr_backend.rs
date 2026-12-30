//! ANR as the backend of ray reconstruction, temporal upscaling and frame generation.

use std::sync::Arc;

use orr_anr::{
    AnrSdk, FgCamera, FgInputs, FrameGeneration, RayReconstruction, RrInputs, SrInputs,
    SuperResolution,
};
use orr_gpu::{
    CommandList, ComputePipeline, Device, Hazards, ImageSlots, ShaderStage, SpecData, Stages,
    Texture, ViewDesc,
};
use orr_math::jitter::{jitter, jitter_phases, mip_bias};
use orr_math::{DMat4, DVec3, Vec3};

use crate::frame_generation::{FAR_M, previous_clip_from_clip};
use crate::modes::{nearest_mode, quality_render};
use crate::shaders::overlay;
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
    overlay: Arc<ComputePipeline>,
}

impl Anr {
    /// Initializes ANR on `device`, which runs its fastest kernels when made with
    /// [`AnrSdk::device_hooks`].
    pub fn new(device: &Device) -> Result<Self> {
        let sdk = AnrSdk::new(device)?;
        let stage = ShaderStage::new(device, &overlay::MODULE, "main", SpecData::default())?;
        Ok(Self {
            sdk,
            device: device.clone(),
            overlay: Arc::new(device.create_compute_pipeline(&stage, "overlay")?),
        })
    }

    fn denoiser(
        &self,
        render: [u32; 2],
        output: [u32; 2],
        mode: ReconstructionMode,
    ) -> Result<Box<dyn ReconstructionFeature>> {
        Ok(Box::new(Denoiser {
            feature: RayReconstruction::new(&self.sdk, render, output)?,
            mode,
            phases: jitter_phases(render, output),
            anchor: None,
            device: self.device.clone(),
            overlay: Arc::clone(&self.overlay),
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
    /// The camera position the matrices' world is relative to, from the last history reset.
    anchor: Option<DVec3>,
    device: Device,
    overlay: Arc<ComputePipeline>,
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
        let [x, y, _] = self.overlay.workgroup();
        let groups = [output_width.div_ceil(x), output_height.div_ceil(y), 1];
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
        let anchor = match self.anchor {
            Some(a) if !inputs.reset => a,
            _ => *self.anchor.insert(view.position),
        };
        let world_from_view =
            DMat4::from_rotation_translation(view.rotation.as_dquat(), view.position - anchor);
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
                view_from_world: world_from_view.inverse().as_mat4().to_cols_array_2d(),
                clip_from_view: clip_from_view.to_cols_array_2d(),
                near: view.projection.near,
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
        Ok(Box::new(FrameGeneration::new(&self.sdk, backbuffer, hdr)?))
    }

    fn interpolation_check(&self) -> Option<InterpolationCheck> {
        Some(FrameGeneration::interpolation_disabled)
    }
}

impl FrameGenerationFeature for FrameGeneration {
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
            near: camera.projection.near,
            far: FAR_M,
        };
        let count = inputs.outputs.len() as u32;
        for (index, interpolated) in (1..).zip(inputs.outputs) {
            let fg = FgInputs {
                backbuffer: inputs.backbuffer,
                depth: inputs.depth,
                motion: inputs.motion,
                interpolated,
                // Every image of the frame writes the same answer.
                disable_interpolation: inputs.disable_interpolation.filter(|_| index == 1),
                camera,
                jitter: inputs.jitter,
                reset: inputs.reset,
                frame_id: inputs.frame_id,
            };
            FrameGeneration::record(self, list, &fg, index, count)?;
        }
        Ok(())
    }
}
