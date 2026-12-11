//! Temporal upscaling and antialiasing: `MTL4FXTemporalScaler` on orr textures.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLPixelFormat, MTLTexture};
use objc2_metal_fx::{
    MTL4FXTemporalScaler, MTLFXFrameInterpolatableScaler, MTLFXTemporalScalerBase,
    MTLFXTemporalScalerDescriptor,
};
use orr_gpu::interop::{defer_after_submitted, raw_device, texture_handle};
use orr_gpu::{CommandList, Device, Texture};

use crate::{Error, Input, Keep, ScaleRange, check_usage, encode_after_list, held, support};

/// Temporal upscaling's inputs at render resolution and its output at output resolution, with
/// orr's conventions; [`TemporalScaler::record`] converts them to MetalFX's.
#[derive(Clone, Copy)]
pub struct TemporalInputs<'a> {
    /// HDR color, multiplied by [`Self::pre_exposure`].
    pub color: &'a Texture,
    /// Reverse-Z device depth.
    pub depth: &'a Texture,
    /// Unjittered motion, previous UV minus current UV.
    pub motion: &'a Texture,
    /// $1 \times 1$: the exposure that brings `color / pre_exposure` to the tonemapper's range;
    /// `None` for color already exposed.
    pub exposure: Option<&'a Texture>,
    /// The factor [`Self::color`] was multiplied by, which MetalFX divides out; 1 when it was
    /// not.
    pub pre_exposure: f32,
    /// The upscaled color, at output resolution.
    pub output: &'a Texture,
    /// Drops the history.
    pub reset: bool,
    /// orr's jitter for this frame: the projection samples each pixel at its center minus this
    /// value, in render pixels, y down.
    pub jitter: [f32; 2],
}

/// One view's temporal upscaling at a fixed render and output size. The effect is made at the
/// first [`record`](Self::record), from its inputs' formats.
pub struct TemporalScaler {
    device: Device,
    render: [u32; 2],
    output: [u32; 2],
    made: Option<Made>,
}

struct Made {
    raw: Retained<ProtocolObject<dyn MTL4FXTemporalScaler>>,
    formats: Formats,
}

#[derive(Clone, Copy, PartialEq)]
struct Formats {
    color: MTLPixelFormat,
    depth: MTLPixelFormat,
    motion: MTLPixelFormat,
    output: MTLPixelFormat,
}

impl TemporalScaler {
    /// The device's input scale range, or why it has none.
    pub fn scale_range(device: &Device) -> Result<ScaleRange, Error> {
        support(device)
            .temporal
            .ok_or(Error::Unsupported("temporal scaler"))
    }

    /// A scaler from `render` to `output`, whose scale must be within
    /// [`scale_range`](Self::scale_range).
    pub fn new(device: &Device, render: [u32; 2], output: [u32; 2]) -> Result<Self, Error> {
        Self::scale_range(device)?.check(render, output)?;
        Ok(Self {
            device: device.clone(),
            render,
            output,
            made: None,
        })
    }

    /// Render resolution, fixed for the scaler's lifetime.
    pub fn render_size(&self) -> [u32; 2] {
        self.render
    }

    /// Output resolution, fixed for the scaler's lifetime.
    pub fn output_size(&self) -> [u32; 2] {
        self.output
    }

    /// The effect, for a frame interpolator to link to; `None` before the first record.
    pub fn interpolatable(&self) -> Option<&ProtocolObject<dyn MTLFXFrameInterpolatableScaler>> {
        self.made
            .as_ref()
            .map(|m| ProtocolObject::from_ref(&*m.raw))
    }

    /// Records the upscale into `list`, which must be on a queue of the scaler's device.
    pub fn record(
        &mut self,
        list: &mut CommandList<'_>,
        inputs: &TemporalInputs<'_>,
    ) -> Result<(), Error> {
        let raw = texture_handle;
        let formats = Formats {
            color: raw(inputs.color).pixelFormat(),
            depth: raw(inputs.depth).pixelFormat(),
            motion: raw(inputs.motion).pixelFormat(),
            output: raw(inputs.output).pixelFormat(),
        };
        // Inputs of other formats need another effect, which starts without history.
        let mut reset = inputs.reset;
        if self.made.as_ref().is_some_and(|m| m.formats != formats) {
            self.release();
            reset = true;
        }
        let made = match &mut self.made {
            Some(m) => m,
            None => self
                .made
                .insert(Made::new(&self.device, self.render, self.output, formats)?),
        };
        let s = &made.raw;
        let e = &**s;
        // SAFETY: usage queries of a live effect.
        let need = unsafe {
            [
                e.colorTextureUsage(),
                e.depthTextureUsage(),
                e.motionTextureUsage(),
                e.outputTextureUsage(),
            ]
        };
        check_usage(Input::Color, raw(inputs.color), need[0])?;
        check_usage(Input::Depth, raw(inputs.depth), need[1])?;
        check_usage(Input::Motion, raw(inputs.motion), need[2])?;
        check_usage(Input::Output, raw(inputs.output), need[3])?;
        let effect = Keep(s.clone());
        let (color, depth) = (held(inputs.color), held(inputs.depth));
        let (motion, output) = (held(inputs.motion), held(inputs.output));
        let exposure = inputs.exposure.map(held);
        let (pre_exposure, render) = (inputs.pre_exposure, self.render);
        let [x, y] = crate::conventions::jitter(inputs.jitter);
        let [mx, my] = crate::conventions::motion_scale(self.render);
        encode_after_list(list, move |buffer| {
            let s = effect.get();
            // SAFETY: setters of a live effect, with textures of the formats and sizes it was
            // made for, then a Metal 4 effect encoding into a Metal 4 command buffer of its
            // device.
            unsafe {
                s.setColorTexture(Some(color.get()));
                s.setDepthTexture(Some(depth.get()));
                s.setMotionTexture(Some(motion.get()));
                s.setOutputTexture(Some(output.get()));
                s.setExposureTexture(exposure.as_ref().map(Keep::get));
                s.setPreExposure(pre_exposure);
                s.setInputContentWidth(render[0] as usize);
                s.setInputContentHeight(render[1] as usize);
                s.setJitterOffsetX(x);
                s.setJitterOffsetY(y);
                s.setMotionVectorScaleX(mx);
                s.setMotionVectorScaleY(my);
                s.setDepthReversed(true);
                s.setReset(reset);
                s.encodeToCommandBuffer(buffer);
            }
        });
        Ok(())
    }
}

impl Made {
    fn new(device: &Device, render: [u32; 2], output: [u32; 2], f: Formats) -> Result<Self, Error> {
        let rd = raw_device(device);
        let compiler = crate::compiler(rd.device)?;
        // SAFETY: descriptor setters and effect creation on a live device and compiler.
        let raw = unsafe {
            let d = MTLFXTemporalScalerDescriptor::new();
            d.setColorTextureFormat(f.color);
            d.setDepthTextureFormat(f.depth);
            d.setMotionTextureFormat(f.motion);
            d.setOutputTextureFormat(f.output);
            d.setInputWidth(render[0] as usize);
            d.setInputHeight(render[1] as usize);
            d.setOutputWidth(output[0] as usize);
            d.setOutputHeight(output[1] as usize);
            d.setAutoExposureEnabled(false);
            d.newTemporalScalerWithDevice_compiler(rd.device, &compiler)
        }
        .ok_or_else(|| Error::Create {
            effect: "temporal scaler",
            formats: format!(
                "color {:?}, depth {:?}, motion {:?}, output {:?}",
                f.color, f.depth, f.motion, f.output
            ),
        })?;
        Ok(Self { raw, formats: f })
    }
}

impl TemporalScaler {
    /// Releases the effect once the GPU is done with it.
    fn release(&mut self) {
        if let Some(m) = self.made.take() {
            let raw = Keep(m.raw);
            defer_after_submitted(&self.device, move || drop(raw));
        }
    }
}

impl Drop for TemporalScaler {
    fn drop(&mut self) {
        self.release();
    }
}

// SAFETY: one thread at a time configures and encodes the effect (`record` takes `&mut self`),
// and MetalFX effects, like the command buffers they encode into, may move between threads.
unsafe impl Send for TemporalScaler {}
