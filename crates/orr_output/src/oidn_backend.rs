//! Open Image Denoise as the backend of ray reconstruction.

use std::sync::Arc;

use orr_gpu::{CommandList, Device};
use orr_math::jitter::{jitter, jitter_phases, mip_bias};
use orr_oidn::{Denoiser, Inputs, MAX_SCALE, Model, Network};

use crate::modes::{nearest_mode, quality_render};
use crate::{
    GuideReads, ReconstructionBackend, ReconstructionFeature, ReconstructionInputs,
    ReconstructionMode, ReconstructionSupport, Result, UpscaleQuality,
};

/// Open Image Denoise's temporal denoiser and upscaler on one device, as a
/// [`ReconstructionBackend`].
#[derive(Clone)]
pub struct Oidn {
    network: Arc<Network>,
}

impl Oidn {
    /// Puts the network of `weights`, the bytes of a file [`Model::new`] takes, on `device`, and
    /// compiles its pipelines.
    pub fn new(device: &Device, weights: &[u8]) -> Result<Self> {
        let network = Network::new(device, &Model::new(weights)?)?;
        Ok(Self {
            network: Arc::new(network),
        })
    }

    fn denoiser(
        &self,
        render: [u32; 2],
        output: [u32; 2],
        mode: ReconstructionMode,
    ) -> Result<Box<dyn ReconstructionFeature>> {
        Ok(Box::new(View {
            denoiser: Denoiser::new(&self.network, render, output)?,
            mode,
            phases: jitter_phases(render, output),
        }))
    }
}

impl ReconstructionBackend for Oidn {
    fn support(&self) -> ReconstructionSupport {
        ReconstructionSupport {
            available: true,
            dlaa: true,
            min_output: [1, 1],
            scale: Some([1.0, MAX_SCALE]),
        }
    }

    fn reads(&self) -> GuideReads {
        GuideReads {
            depth_change: true,
            ..GuideReads::default()
        }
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

struct View {
    denoiser: Denoiser,
    mode: ReconstructionMode,
    phases: u32,
}

impl ReconstructionFeature for View {
    fn mode(&self) -> ReconstructionMode {
        self.mode
    }

    fn render_size(&self) -> [u32; 2] {
        self.denoiser.render_size()
    }

    fn output_size(&self) -> [u32; 2] {
        self.denoiser.output_size()
    }

    fn jitter(&self, frame: u64) -> [f32; 2] {
        jitter(frame, self.phases)
    }

    fn mip_bias(&self) -> f32 {
        mip_bias(self.denoiser.render_size(), self.denoiser.output_size())
    }

    fn record(
        &mut self,
        list: &mut CommandList<'_>,
        inputs: &ReconstructionInputs<'_>,
    ) -> Result<()> {
        let depth_change = inputs
            .depth_change
            .expect("the backend reads the depth change, which views then hold");
        self.denoiser.record(
            list,
            &Inputs {
                color: inputs.color,
                depth: inputs.depth,
                depth_change,
                motion: inputs.motion,
                diffuse_albedo: inputs.diffuse_albedo,
                specular_albedo: inputs.specular_albedo,
                normal_roughness: inputs.normal_roughness,
                transparency: inputs.transparency,
                output: inputs.output,
                near: inputs.view.projection.near(),
                jitter: inputs.view.jitter.to_array(),
                reset: inputs.reset,
            },
        )?;
        Ok(())
    }
}
