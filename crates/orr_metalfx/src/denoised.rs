//! Denoising and upscaling of path-traced radiance: `MTL4FXTemporalDenoisedScaler` on orr
//! textures.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLPixelFormat, MTLTexture};
use objc2_metal_fx::{
    MTL4FXTemporalDenoisedScaler, MTLFXFrameInterpolatableScaler, MTLFXTemporalDenoisedScalerBase,
    MTLFXTemporalDenoisedScalerDescriptor,
};
use orr_gpu::interop::{defer_after_submitted, raw_device, texture_handle};
use orr_gpu::{
    Allocation, CommandList, Device, Format, Hazards, MemoryKind, Stages, Texture, TextureDesc,
    TextureMemory, TextureRegion, TextureUsage,
};

use crate::{
    Error, Float4x4, Input, Keep, ScaleRange, check_usage, encode_after_list, held, support,
};

/// What the effect is told its color is pre-exposed by, set per variant by the recorder.
pub static PRE_EXPOSURE_TRIAL: AtomicU32 = AtomicU32::new(1);

/// Frames over which the pre-exposure goes from 1 to [`PRE_EXPOSURE_TRIAL`], and then as many back;
/// 0 to stay there.
pub static PRE_EXPOSURE_RAMP: AtomicU32 = AtomicU32::new(0);

/// Experiment: what the effect is given in place of its inputs, to find which of them changes the
/// picture's brightness.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Trial {
    /// Inputs to leave out or replace by a constant: the sum of `Trial::NO_HIT_DISTANCE` and the like.
    pub flat: u32,
    /// Replaces the pre-exposure.
    pub pre_exposure: Option<f32>,
    /// The value of an exposure texture.
    pub exposure: Option<f32>,
    /// A denoise strength mask of one value.
    pub strength: Option<f32>,
    /// A reactive mask of one value.
    pub reactive: Option<f32>,
}

impl Trial {
    /// orr's own inputs.
    pub const NONE: Self = Self {
        flat: 0,
        pre_exposure: None,
        exposure: None,
        strength: None,
        reactive: None,
    };
    /// Leaves the specular hit distance out.
    pub const NO_HIT_DISTANCE: u32 = 1;
    /// Leaves the transparency overlay out.
    pub const NO_OVERLAY: u32 = 2;
    /// Diffuse albedo 0.5.
    pub const DIFFUSE: u32 = 4;
    /// Specular albedo 0.04.
    pub const SPECULAR: u32 = 8;
    /// Roughness 1.
    pub const ROUGHNESS: u32 = 16;
    /// Normals along +Z.
    pub const NORMAL: u32 = 32;
    /// Device depth 0.02.
    pub const DEPTH: u32 = 64;
    /// Both matrices transposed.
    pub const TRANSPOSED: u32 = 128;
    /// Automatic exposure.
    pub const AUTO_EXPOSURE: u32 = 256;
    /// Drops the history every frame.
    pub const RESET: u32 = 512;
    /// Diffuse albedo 0.
    pub const BLACK: u32 = 1024;
    /// A projection whose clip space has +y up the image, as Metal's has, where orr's has it down.
    pub const Y_UP: u32 = 2048;
}

/// The trial in force, set per variant.
pub static TRIAL: Mutex<Trial> = Mutex::new(Trial::NONE);

/// An image of one value, and the memory it was filled from.
struct Constant {
    format: Format,
    value: [f32; 4],
    texture: Arc<Texture>,
    _from: Allocation<u8>,
}

/// Ray reconstruction's inputs at render resolution and its output at output resolution, with
/// orr's conventions.
#[derive(Clone, Copy)]
pub struct DenoisedInputs<'a> {
    /// Pre-exposed HDR radiance.
    pub color: &'a Texture,
    /// Reverse-Z device depth.
    pub depth: &'a Texture,
    /// Unjittered motion, previous UV minus current UV.
    pub motion: &'a Texture,
    /// Diffuse albedo of the surface each pixel shows.
    pub diffuse_albedo: &'a Texture,
    /// Specular albedo of the surface each pixel shows.
    pub specular_albedo: &'a Texture,
    /// World-space normal in RGB.
    pub normal: &'a Texture,
    /// Linear roughness in R.
    pub roughness: &'a Texture,
    /// m from each surface to its mirror reflection's hit.
    pub specular_hit_distance: Option<&'a Texture>,
    /// Premultiplied linear color with coverage in alpha, composited after denoising.
    pub transparency: Option<&'a Texture>,
    /// The denoised radiance, at output resolution.
    pub output: &'a Texture,
    /// Drops the history.
    pub reset: bool,
    /// orr's jitter: each sample sits at its pixel center minus this, render pixels, y down.
    pub jitter: [f32; 2],
    /// The world-to-view matrix, with world relative to a point that stays put while the
    /// history lasts.
    pub world_to_view: Float4x4,
    /// The unjittered projection.
    pub view_to_clip: Float4x4,
}

/// One view's ray reconstruction at a fixed render and output size. The effect is made at the
/// first [`record`](Self::record), from its inputs' formats.
pub struct DenoisedScaler {
    device: Device,
    render: [u32; 2],
    output: [u32; 2],
    made: Option<Made>,
    constants: Vec<Constant>,
    frame: u32,
}

struct Made {
    raw: Retained<ProtocolObject<dyn MTL4FXTemporalDenoisedScaler>>,
    formats: Formats,
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct Formats {
    color: MTLPixelFormat,
    depth: MTLPixelFormat,
    motion: MTLPixelFormat,
    diffuse: MTLPixelFormat,
    specular: MTLPixelFormat,
    normal: MTLPixelFormat,
    roughness: MTLPixelFormat,
    hit_distance: Option<MTLPixelFormat>,
    transparency: Option<MTLPixelFormat>,
    output: MTLPixelFormat,
    auto_exposure: bool,
    strength: bool,
    reactive: bool,
}

impl DenoisedScaler {
    /// The device's scale range, or why it has none.
    pub fn scale_range(device: &Device) -> Result<ScaleRange, Error> {
        support(device)
            .denoised
            .ok_or(Error::Unsupported("denoised scaler"))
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
            constants: Vec::new(),
            frame: 0,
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

    /// The image of `value` in every pixel, made and filled in `list` the first time.
    fn constant(
        &mut self,
        list: &mut CommandList<'_>,
        format: Format,
        size: [u32; 2],
        value: [f32; 4],
    ) -> Arc<Texture> {
        let known = |c: &Constant| {
            c.format == format && c.value == value && c.texture.desc().extent[..2] == size
        };
        if let Some(c) = self.constants.iter().find(|c| known(c)) {
            return Arc::clone(&c.texture);
        }
        let half = |v: f32| half::f16::from_f32(v).to_le_bytes();
        let pixel: Vec<u8> = match format {
            Format::R32Float => value[0].to_le_bytes().to_vec(),
            Format::R16Float => half(value[0]).to_vec(),
            _ => value.into_iter().flat_map(half).collect(),
        };
        let bytes = pixel.repeat((size[0] * size[1]) as usize);
        let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        let texture = self
            .device
            .create_texture(
                &TextureDesc::d2(format, size[0], size[1], usage),
                TextureMemory::Dedicated,
                "metalfx trial",
            )
            .expect("a texture");
        let texture = Arc::new(texture);
        let mut from = self
            .device
            .gpu_malloc::<u8>(MemoryKind::Upload, bytes.len() as u64, "metalfx trial")
            .expect("upload memory");
        from.as_mut_slice().expect("mapped").copy_from_slice(&bytes);
        list.copy_to_texture(
            &texture,
            &TextureRegion::whole_mip(texture.desc(), 0),
            from.gpu(),
        );
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        self.constants.push(Constant {
            format,
            value,
            texture: Arc::clone(&texture),
            _from: from,
        });
        texture
    }

    /// Records the reconstruction into `list`, on a queue of the scaler's device.
    pub fn record(
        &mut self,
        list: &mut CommandList<'_>,
        inputs: &DenoisedInputs<'_>,
    ) -> Result<(), Error> {
        let trial = *TRIAL.lock().expect("trial");
        let has = |bit: u32| trial.flat & bit != 0;
        let render = self.render;
        let mut inputs = *inputs;
        let mut one =
            |list: &mut CommandList<'_>, format, value| self.constant(list, format, render, value);
        let diffuse = match (has(Trial::BLACK), has(Trial::DIFFUSE)) {
            (true, _) => Some(0.0),
            (_, true) => Some(0.5),
            _ => None,
        }
        .map(|v| one(list, Format::Rgba16Float, [v, v, v, 1.0]));
        let specular =
            has(Trial::SPECULAR).then(|| one(list, Format::Rgba16Float, [0.04, 0.04, 0.04, 1.0]));
        let roughness = has(Trial::ROUGHNESS).then(|| one(list, Format::R16Float, [1.0; 4]));
        let normal =
            has(Trial::NORMAL).then(|| one(list, Format::Rgba16Float, [0.0, 0.0, 1.0, 1.0]));
        let depth = has(Trial::DEPTH).then(|| one(list, Format::R32Float, [0.02; 4]));
        let strength = trial.strength.map(|v| one(list, Format::R16Float, [v; 4]));
        let reactive = trial.reactive.map(|v| one(list, Format::R16Float, [v; 4]));
        let exposure = trial
            .exposure
            .map(|v| self.constant(list, Format::R16Float, [1, 1], [v; 4]));
        inputs.diffuse_albedo = diffuse.as_deref().unwrap_or(inputs.diffuse_albedo);
        inputs.specular_albedo = specular.as_deref().unwrap_or(inputs.specular_albedo);
        inputs.roughness = roughness.as_deref().unwrap_or(inputs.roughness);
        inputs.normal = normal.as_deref().unwrap_or(inputs.normal);
        inputs.depth = depth.as_deref().unwrap_or(inputs.depth);
        if has(Trial::NO_HIT_DISTANCE) {
            inputs.specular_hit_distance = None;
        }
        if has(Trial::NO_OVERLAY) {
            inputs.transparency = None;
        }
        if has(Trial::TRANSPOSED) {
            inputs.world_to_view = transposed(inputs.world_to_view);
            inputs.view_to_clip = transposed(inputs.view_to_clip);
        }
        if has(Trial::Y_UP) {
            let mut m = inputs.view_to_clip.to_cols_array_2d();
            for column in &mut m {
                column[1] = -column[1];
            }
            inputs.view_to_clip = Float4x4::from_cols_array_2d(&m);
        }
        inputs.reset |= has(Trial::RESET);
        let inputs = &inputs;

        let raw = texture_handle;
        let fmt = |t: &Texture| raw(t).pixelFormat();
        let formats = Formats {
            color: fmt(inputs.color),
            depth: fmt(inputs.depth),
            motion: fmt(inputs.motion),
            diffuse: fmt(inputs.diffuse_albedo),
            specular: fmt(inputs.specular_albedo),
            normal: fmt(inputs.normal),
            roughness: fmt(inputs.roughness),
            hit_distance: inputs.specular_hit_distance.map(fmt),
            transparency: inputs.transparency.map(fmt),
            output: fmt(inputs.output),
            auto_exposure: has(Trial::AUTO_EXPOSURE),
            strength: strength.is_some(),
            reactive: reactive.is_some(),
        };
        // An input that comes or goes, such as the transparency overlay, needs another effect,
        // which starts without history.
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
        let (diffuse, specular) = (held(inputs.diffuse_albedo), held(inputs.specular_albedo));
        let (normal, roughness) = (held(inputs.normal), held(inputs.roughness));
        let hit_distance = inputs.specular_hit_distance.map(held);
        let transparency = inputs.transparency.map(held);
        let (strength, reactive) = (strength.as_deref().map(held), reactive.as_deref().map(held));
        let exposure = exposure.as_deref().map(held);
        let [x, y] = crate::conventions::jitter(inputs.jitter);
        let [mx, my] = crate::conventions::motion_scale(self.render);
        let (world_to_view, view_to_clip) = (inputs.world_to_view, inputs.view_to_clip);
        let most = PRE_EXPOSURE_TRIAL.load(Ordering::Relaxed) as f32;
        let pre_exposure = match PRE_EXPOSURE_RAMP.load(Ordering::Relaxed) {
            0 => most,
            ramp => {
                self.frame += 1;
                let at = (self.frame % (2 * ramp)) as f32 / ramp as f32;
                most.powf(if at > 1.0 { 2.0 - at } else { at })
            }
        };
        let pre_exposure = trial.pre_exposure.unwrap_or(pre_exposure);
        encode_after_list(list, move |buffer| {
            let s = effect.get();
            // SAFETY: setters of a live effect, with textures of the formats and sizes it was
            // made for.
            unsafe {
                s.setColorTexture(Some(color.get()));
                s.setDepthTexture(Some(depth.get()));
                s.setMotionTexture(Some(motion.get()));
                s.setDiffuseAlbedoTexture(Some(diffuse.get()));
                s.setSpecularAlbedoTexture(Some(specular.get()));
                s.setNormalTexture(Some(normal.get()));
                s.setRoughnessTexture(Some(roughness.get()));
                s.setSpecularHitDistanceTexture(hit_distance.as_ref().map(Keep::get));
                s.setTransparencyOverlayTexture(transparency.as_ref().map(Keep::get));
                s.setOutputTexture(Some(output.get()));
                // The color is pre-exposed, and the history drops at each step of the
                // pre-exposure.
                s.setExposureTexture(exposure.as_ref().map(Keep::get));
                s.setDenoiseStrengthMaskTexture(strength.as_ref().map(Keep::get));
                s.setReactiveMaskTexture(reactive.as_ref().map(Keep::get));
                s.setPreExposure(pre_exposure);
                s.setJitterOffsetX(x);
                s.setJitterOffsetY(y);
                s.setMotionVectorScaleX(mx);
                s.setMotionVectorScaleY(my);
                s.setDepthReversed(true);
                s.setShouldResetHistory(reset);
            }
            crate::ext::set_scaler_matrices(
                ProtocolObject::from_ref(s),
                world_to_view,
                view_to_clip,
            );
            // SAFETY: a Metal 4 effect encoding into a Metal 4 command buffer of its device.
            unsafe { s.encodeToCommandBuffer(buffer) }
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
            let d = MTLFXTemporalDenoisedScalerDescriptor::new();
            d.setColorTextureFormat(f.color);
            d.setDepthTextureFormat(f.depth);
            d.setMotionTextureFormat(f.motion);
            d.setDiffuseAlbedoTextureFormat(f.diffuse);
            d.setSpecularAlbedoTextureFormat(f.specular);
            d.setNormalTextureFormat(f.normal);
            d.setRoughnessTextureFormat(f.roughness);
            if let Some(h) = f.hit_distance {
                d.setSpecularHitDistanceTextureEnabled(true);
                d.setSpecularHitDistanceTextureFormat(h);
            }
            if let Some(t) = f.transparency {
                d.setTransparencyOverlayTextureEnabled(true);
                d.setTransparencyOverlayTextureFormat(t);
            }
            d.setOutputTextureFormat(f.output);
            d.setInputWidth(render[0] as usize);
            d.setInputHeight(render[1] as usize);
            d.setOutputWidth(output[0] as usize);
            d.setOutputHeight(output[1] as usize);
            d.setAutoExposureEnabled(f.auto_exposure);
            if f.strength {
                d.setDenoiseStrengthMaskTextureEnabled(true);
                d.setDenoiseStrengthMaskTextureFormat(MTLPixelFormat::R16Float);
            }
            if f.reactive {
                d.setReactiveMaskTextureEnabled(true);
                d.setReactiveMaskTextureFormat(MTLPixelFormat::R16Float);
            }
            d.newTemporalDenoisedScalerWithDevice_compiler(rd.device, &compiler)
        }
        .ok_or_else(|| Error::Create {
            effect: "denoised scaler",
            formats: format!("{f:?}"),
        })?;
        Ok(Self { raw, formats: f })
    }
}

fn transposed(m: Float4x4) -> Float4x4 {
    let m = m.to_cols_array_2d();
    Float4x4::from_cols_array_2d(&std::array::from_fn(|c| std::array::from_fn(|r| m[r][c])))
}

impl DenoisedScaler {
    /// Releases the effect once the GPU is done with it.
    fn release(&mut self) {
        if let Some(m) = self.made.take() {
            let raw = Keep(m.raw);
            defer_after_submitted(&self.device, move || drop(raw));
        }
    }
}

impl Drop for DenoisedScaler {
    fn drop(&mut self) {
        self.release();
    }
}

// SAFETY: one thread at a time configures and encodes the effect (`record` takes `&mut self`),
// and MetalFX effects, like the command buffers they encode into, may move between threads.
unsafe impl Send for DenoisedScaler {}
