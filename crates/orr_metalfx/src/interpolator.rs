//! Frame interpolation between two displayed frames: `MTL4FXFrameInterpolator` on orr textures.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLPixelFormat, MTLTexture};
use objc2_metal_fx::{
    MTL4FXFrameInterpolator, MTLFXFrameInterpolatorBase, MTLFXFrameInterpolatorDescriptor,
};
use orr_gpu::interop::{defer_after_submitted, raw_device, texture_handle};
use orr_gpu::{CommandList, Device, Texture};

use crate::ext::{
    enable_interpolator_distortion, set_interpolator_distortion, set_interpolator_matrices,
};
use crate::{Error, Float4x4, Input, Keep, check_usage, encode_after_list, held};

/// One interpolated image's inputs, with orr's conventions.
#[derive(Clone, Copy)]
pub struct InterpolatorInputs<'a> {
    /// The frame to interpolate toward, display-encoded and without UI.
    pub color: &'a Texture,
    /// The frame before it, like [`Self::color`].
    pub previous_color: &'a Texture,
    /// Reverse-Z device depth of [`Self::color`], at its render extent.
    pub depth: &'a Texture,
    /// Unjittered motion of [`Self::color`], previous UV minus current UV, at its render
    /// extent.
    pub motion: &'a Texture,
    /// RGBA16F bidirectional distortion field, while the image is warped.
    pub distortion: Option<&'a Texture>,
    /// The interpolated image, in the format and size of [`Self::color`].
    pub output: &'a Texture,
    /// The previous frame is unrelated to this one, as after a camera cut.
    pub reset: bool,
    /// orr's jitter of [`Self::depth`] and [`Self::motion`], render pixels.
    pub jitter: [f32; 2],
    /// Seconds between [`Self::previous_color`] and [`Self::color`].
    pub delta_time: f32,
    /// The near plane's distance, m.
    pub near: f32,
    /// A far distance, m. Finite, though the projection has no far plane.
    pub far: f32,
    /// Vertical field of view, radians.
    pub fov_y: f32,
    /// Width over height of [`Self::color`].
    pub aspect: f32,
    /// The world-to-view matrix, with world relative to a point that stays put while the
    /// history lasts.
    pub world_to_view: Float4x4,
    /// The projection.
    pub view_to_clip: Float4x4,
}

/// Frame interpolation for one display image format and size. The effect is made at the first
/// [`record`](Self::record), from its inputs, and made again when the render extent or the
/// distortion field comes or goes.
pub struct FrameInterpolator {
    device: Device,
    made: Option<Made>,
}

struct Made {
    raw: Retained<ProtocolObject<dyn MTL4FXFrameInterpolator>>,
    key: Key,
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct Key {
    color: MTLPixelFormat,
    depth: MTLPixelFormat,
    motion: MTLPixelFormat,
    input: [u32; 2],
    output: [u32; 2],
    distortion: bool,
}

impl FrameInterpolator {
    /// Whether `device` runs Metal 4 frame interpolation.
    pub fn supported(device: &Device) -> bool {
        crate::support(device).interpolation
    }

    /// An interpolator on `device`, which must run Metal 4 frame interpolation.
    pub fn new(device: &Device) -> Result<Self, Error> {
        if !Self::supported(device) {
            return Err(Error::Unsupported("frame interpolator"));
        }
        Ok(Self {
            device: device.clone(),
            made: None,
        })
    }

    /// Records one interpolated image into `list`, on a queue of the interpolator's device.
    pub fn record(
        &mut self,
        list: &mut CommandList<'_>,
        inputs: &InterpolatorInputs<'_>,
    ) -> Result<(), Error> {
        let raw = texture_handle;
        let extent = |t: &Texture| {
            let e = t.desc().extent;
            [e[0], e[1]]
        };
        let key = Key {
            color: raw(inputs.color).pixelFormat(),
            depth: raw(inputs.depth).pixelFormat(),
            motion: raw(inputs.motion).pixelFormat(),
            input: extent(inputs.depth),
            output: extent(inputs.color),
            distortion: inputs.distortion.is_some(),
        };
        let mut reset = inputs.reset;
        if self.made.as_ref().is_some_and(|m| m.key != key) {
            self.release();
            reset = true;
        }
        let made = match &mut self.made {
            Some(m) => m,
            None => self.made.insert(Made::new(&self.device, key)?),
        };
        let f = &made.raw;
        let e = &**f;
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
        let effect = Keep(f.clone());
        let (color, previous) = (held(inputs.color), held(inputs.previous_color));
        let (depth, motion) = (held(inputs.depth), held(inputs.motion));
        let output = held(inputs.output);
        let distortion = key.distortion.then(|| inputs.distortion.map(held));
        let [mx, my] = crate::conventions::motion_scale(key.input);
        let [x, y] = crate::conventions::jitter(inputs.jitter);
        let i = *inputs;
        let (delta_time, near, far, fov, aspect) =
            (i.delta_time, i.near, i.far, i.fov_y.to_degrees(), i.aspect);
        let (world_to_view, view_to_clip) = (i.world_to_view, i.view_to_clip);
        encode_after_list(list, move |buffer| {
            let f = effect.get();
            // SAFETY: setters of a live effect, with textures of the formats and sizes it was
            // made for.
            unsafe {
                f.setColorTexture(Some(color.get()));
                f.setPrevColorTexture(Some(previous.get()));
                f.setDepthTexture(Some(depth.get()));
                f.setMotionTexture(Some(motion.get()));
                f.setOutputTexture(Some(output.get()));
                f.setUITexture(None);
                f.setMotionVectorScaleX(mx);
                f.setMotionVectorScaleY(my);
                f.setJitterOffsetX(x);
                f.setJitterOffsetY(y);
                f.setDeltaTime(delta_time);
                f.setNearPlane(near);
                f.setFarPlane(far);
                f.setFieldOfView(fov);
                f.setAspectRatio(aspect);
                f.setDepthReversed(true);
                f.setShouldResetHistory(reset);
            }
            let base = ProtocolObject::<dyn MTLFXFrameInterpolatorBase>::from_ref(f);
            set_interpolator_matrices(base, world_to_view, view_to_clip);
            if let Some(d) = &distortion {
                set_interpolator_distortion(base, d.as_ref().map(Keep::get));
            }
            // SAFETY: a Metal 4 effect encoding into a Metal 4 command buffer of its device.
            unsafe { f.encodeToCommandBuffer(buffer) }
        });
        Ok(())
    }

    /// Releases the effect once the GPU is done with it.
    fn release(&mut self) {
        if let Some(m) = self.made.take() {
            let raw = Keep(m.raw);
            defer_after_submitted(&self.device, move || drop(raw));
        }
    }
}

impl Made {
    fn new(device: &Device, k: Key) -> Result<Self, Error> {
        let rd = raw_device(device);
        let compiler = crate::compiler(rd.device)?;
        // SAFETY: descriptor setters and effect creation on a live device and compiler.
        let raw = unsafe {
            let d = MTLFXFrameInterpolatorDescriptor::new();
            d.setColorTextureFormat(k.color);
            d.setOutputTextureFormat(k.color);
            d.setDepthTextureFormat(k.depth);
            d.setMotionTextureFormat(k.motion);
            d.setInputWidth(k.input[0] as usize);
            d.setInputHeight(k.input[1] as usize);
            d.setOutputWidth(k.output[0] as usize);
            d.setOutputHeight(k.output[1] as usize);
            if k.distortion {
                enable_interpolator_distortion(&d);
            }
            d.newFrameInterpolatorWithDevice_compiler(rd.device, &compiler)
        }
        .ok_or_else(|| Error::Create {
            effect: "frame interpolator",
            formats: format!("{k:?}"),
        })?;
        Ok(Self { raw, key: k })
    }
}

impl Drop for FrameInterpolator {
    fn drop(&mut self) {
        self.release();
    }
}

// SAFETY: one thread at a time configures and encodes the effect (`record` takes `&mut self`),
// and MetalFX effects, like the command buffers they encode into, may move between threads.
unsafe impl Send for FrameInterpolator {}
