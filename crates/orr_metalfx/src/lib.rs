//! MetalFX ray reconstruction, temporal upscaling and frame interpolation on orr's Metal 4
//! backend.
//!
//! [`support`] says which effects a device runs. Each effect records into orr command lists and
//! takes orr textures with orr's conventions for jitter and motion:
//!
//! - [`DenoisedScaler`] denoises and upscales path traced radiance, from [`DenoisedInputs`].
//! - [`TemporalScaler`] upscales and anti-aliases color that is not path traced, from
//!   [`TemporalInputs`].
//! - [`FrameInterpolator`] generates an image between two rendered frames, from
//!   [`InterpolatorInputs`].
//!
//! An effect is made at its first `record` call, from its inputs' formats. Effects run through
//! their Metal 4 variants, built on a Metal 4 compiler of their own and encoded into orr's command
//! buffers through [`orr_gpu::interop`]. The crate also binds what `objc2-metal-fx` lacks: the
//! `simd_float4x4` camera matrices, as [`Float4x4`], and the frame interpolator's newer properties.
//! It re-exports [`objc2_metal_fx`], whose types [`TemporalScaler::interpolatable`] and
//! [`DenoisedScaler::interpolatable`] return.

// Off Apple the crate is empty, but rustdoc still renders the links above.
#![cfg_attr(not(target_vendor = "apple"), allow(rustdoc::broken_intra_doc_links))]
#![cfg(target_vendor = "apple")]

mod conventions;
mod denoised;
mod error;
mod ext;
mod interpolator;
mod temporal;

pub use denoised::{DenoisedInputs, DenoisedScaler};
pub use error::Error;
pub use ext::Float4x4;
pub use interpolator::{FrameInterpolator, InterpolatorInputs};
pub use objc2_metal_fx;
pub use temporal::{TemporalInputs, TemporalScaler};

use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTL4CommandBuffer, MTLTexture, MTLTextureUsage};
use objc2_metal_fx::{
    MTLFXFrameInterpolatorDescriptor, MTLFXTemporalDenoisedScalerDescriptor,
    MTLFXTemporalScalerDescriptor,
};
use orr_gpu::interop::raw_device;
use orr_gpu::{CommandList, Device, Texture};

/// The scales an upscaler accepts on a device: output size over input size, per axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaleRange {
    /// The smallest scale.
    pub min: f32,
    /// The largest scale.
    pub max: f32,
}

impl ScaleRange {
    /// Whether `scale` is in the range, ends included.
    pub fn contains(self, scale: f32) -> bool {
        (self.min..=self.max).contains(&scale)
    }

    /// Fails unless rendering at `render` for `output` is in range on both axes.
    pub fn check(self, render: [u32; 2], output: [u32; 2]) -> Result<(), Error> {
        let fits = (0..2).all(|i| self.contains(output[i] as f32 / render[i] as f32));
        if fits {
            Ok(())
        } else {
            Err(Error::Scale {
                render,
                output,
                min: self.min,
                max: self.max,
            })
        }
    }
}

/// The MetalFX effects a device runs on Metal 4 command buffers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Support {
    /// Denoise and upscale, with its scale range.
    pub denoised: Option<ScaleRange>,
    /// Temporal upscale, with its scale range.
    pub temporal: Option<ScaleRange>,
    /// Frame interpolation.
    pub interpolation: bool,
}

/// What `device` supports.
pub fn support(device: &Device) -> Support {
    let d = raw_device(device).device;
    // SAFETY: class queries on a live device.
    unsafe {
        let denoised =
            MTLFXTemporalDenoisedScalerDescriptor::supportsMetal4FX(d).then(|| ScaleRange {
                min: MTLFXTemporalDenoisedScalerDescriptor::supportedInputContentMinScaleForDevice(
                    d,
                ),
                max: MTLFXTemporalDenoisedScalerDescriptor::supportedInputContentMaxScaleForDevice(
                    d,
                ),
            });
        let temporal = MTLFXTemporalScalerDescriptor::supportsMetal4FX(d).then(|| ScaleRange {
            min: MTLFXTemporalScalerDescriptor::supportedInputContentMinScaleForDevice(d),
            max: MTLFXTemporalScalerDescriptor::supportedInputContentMaxScaleForDevice(d),
        });
        Support {
            denoised,
            temporal,
            interpolation: MTLFXFrameInterpolatorDescriptor::supportsMetal4FX(d),
        }
    }
}

/// An effect's input or output, for errors.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Input {
    Color,
    Depth,
    Motion,
    Output,
}

impl Input {
    fn name(self) -> &'static str {
        match self {
            Self::Color => "color",
            Self::Depth => "depth",
            Self::Motion => "motion",
            Self::Output => "output",
        }
    }
}

/// Fails if `texture` lacks usage of `need`.
pub(crate) fn check_usage(
    input: Input,
    texture: &ProtocolObject<dyn MTLTexture>,
    need: MTLTextureUsage,
) -> Result<(), Error> {
    let have = texture.usage();
    if have.contains(need) {
        Ok(())
    } else {
        Err(Error::Usage {
            input: input.name(),
            have,
            need,
        })
    }
}

/// Has `encode` encode an effect into `list`'s command buffer, after everything recorded on the
/// list before, when the list is encoded at submit. An effect encodes the inputs set on it at
/// that moment, so `encode` sets them too. Work recorded on the list afterwards waits for the
/// effect through a barrier, as for orr's own work.
pub(crate) fn encode_after_list(
    list: &mut CommandList<'_>,
    encode: impl FnOnce(&ProtocolObject<dyn MTL4CommandBuffer>) + Send + 'static,
) {
    list.metal_raw(encode);
}

/// An effect or texture handed to the encode and then the release queue: dropped on whichever
/// thread collects garbage, once the GPU is done with it.
pub(crate) struct Keep<T: ?Sized>(pub(crate) Retained<T>);

// SAFETY: effects and textures go through this to the thread that encodes a list, which alone
// uses them then, and are released through it after their last encode; releasing an
// Objective-C object is thread-safe.
unsafe impl<T: ?Sized> Send for Keep<T> {}

impl<T: ?Sized> Keep<T> {
    pub(crate) fn get(&self) -> &T {
        &self.0
    }
}

/// `t`'s Metal texture, held until the effect that sets it has encoded.
pub(crate) fn held(t: &Texture) -> Keep<ProtocolObject<dyn MTLTexture>> {
    Keep(orr_gpu::interop::texture_handle(t).retain())
}

/// A compiler for one effect's pipelines, apart from orr's, which records what it builds into
/// orr's pipeline cache.
pub(crate) fn compiler(
    device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTL4Compiler>>, Error> {
    use objc2_metal::MTLDevice as _;
    device
        .newCompilerWithDescriptor_error(&objc2_metal::MTL4CompilerDescriptor::new())
        .map_err(|e| Error::Create {
            effect: "compiler",
            formats: e.localizedDescription().to_string(),
        })
}
