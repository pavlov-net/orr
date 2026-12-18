//! NGX on an orr_gpu device: device hooks, initialization, and ray reconstruction, super
//! resolution and frame generation recorded into orr command lists.

use std::ffi::CString;
use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use lye::vk;
use orr_gpu::interop::{self, Features};
use orr_gpu::{
    Allocation, CommandList, Device, DeviceHooks, Format, Hazards, MemoryKind, QueueKind, Stages,
    Texture, TextureDesc, TextureMemory, TextureRegion, TextureUsage,
};

use crate::raw::FgCamera;
use crate::{DlssError, Mode, Quality, Support, Uuid, raw};

/// NGX on each device with an SDK or feature alive.
type LiveNgx = Vec<(vk::Device, Arc<Locked<raw::Ngx>>)>;

/// Serializes every NGX call this layer makes; NGX is not thread-safe.
static NGX: Mutex<LiveNgx> = Mutex::new(Vec::new());

fn ngx_lock() -> MutexGuard<'static, LiveNgx> {
    NGX.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// NGX state used only under [`NGX`].
struct Locked<T>(T);

// SAFETY: NGX handles have no thread affinity; every call on them holds the `NGX` lock.
unsafe impl<T> Send for Locked<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for Locked<T> {}

/// How long feature creation waits for its setup commands.
const CREATE_TIMEOUT: Duration = Duration::from_secs(30);

/// The [`DeviceHooks`] that add NGX's instance and device extensions and features.
pub struct DlssDeviceHooks {
    project_id: Uuid,
}

impl DeviceHooks for DlssDeviceHooks {
    fn instance_extensions(&self, _entry: &lye::Entry) -> Vec<CString> {
        let _ngx = ngx_lock();
        raw::instance_extensions(self.project_id).unwrap_or_else(|e| {
            log::warn!("NGX instance extensions: {e}");
            Vec::new()
        })
    }

    fn device_extensions(
        &self,
        instance: &lye::Instance,
        adapter: vk::PhysicalDevice,
    ) -> Vec<CString> {
        let _ngx = ngx_lock();
        // SAFETY: orr passes a physical device of `instance`.
        unsafe { raw::device_extensions(instance, adapter, self.project_id) }.unwrap_or_else(|e| {
            log::warn!("NGX device extensions: {e}");
            Vec::new()
        })
    }

    fn device_features(&self, _adapter: vk::PhysicalDevice, features: &mut Features<'_>) {
        raw::enable_features(features.vulkan_1_4);
    }
}

/// One SDK's share of its device's NGX, released once the SDK and every feature made from it
/// are gone. NGX allows one initialization per device and its shutdown ends it for every
/// user, so the last share of a device shuts it down.
struct NgxInstance(ManuallyDrop<Arc<Locked<raw::Ngx>>>);

impl Drop for NgxInstance {
    fn drop(&mut self) {
        let mut live = ngx_lock();
        // Two references left are the list's and this one.
        live.retain(|(_, ngx)| !Arc::ptr_eq(ngx, &self.0) || Arc::strong_count(ngx) > 2);
        // SAFETY: dropped once, here.
        unsafe { ManuallyDrop::drop(&mut self.0) };
    }
}

/// NGX initialized on an orr_gpu device. Every NGX call made through this API is serialized
/// across threads. Every SDK on a device shares one NGX instance.
#[derive(Clone)]
pub struct DlssSdk {
    ngx: Arc<NgxInstance>,
    gpu: Device,
}

impl DlssSdk {
    /// The hooks to create the device with; [`DlssSdk::new`] needs their extensions.
    pub fn device_hooks(project_id: Uuid) -> DlssDeviceHooks {
        DlssDeviceHooks { project_id }
    }

    /// Initializes NGX on `gpu`, which was created with [`DlssSdk::device_hooks`]. While an SDK
    /// or feature is alive on the device, a new SDK shares its NGX and the `project_id` NGX
    /// started with.
    pub fn new(gpu: &Device, project_id: Uuid) -> Result<Self, DlssError> {
        let device = interop::raw_device(gpu);
        let handle = device.device.handle();
        let mut live = ngx_lock();
        let ngx = match live.iter().find(|(d, _)| *d == handle) {
            Some((_, ngx)) => Arc::clone(ngx),
            None => {
                // SAFETY: the physical device belongs to the instance.
                let wanted = unsafe {
                    raw::device_extensions(device.instance, device.physical_device, project_id)?
                };
                if let Some(missing) = wanted.iter().find(|e| !device.has_extension(e)) {
                    return Err(DlssError::MissingExtension(
                        missing.to_string_lossy().into_owned(),
                    ));
                }
                let vulkan = raw::Vulkan {
                    entry: device.entry,
                    instance: device.instance,
                    physical_device: device.physical_device,
                    device: device.device,
                };
                // SAFETY: the device has NGX's extensions, `live` shows no `Ngx` on it, and
                // `NgxInstance` is released before it: the SDK and every feature hold the
                // device or release through its garbage list.
                let ngx = Arc::new(Locked(unsafe { raw::Ngx::new(vulkan, project_id)? }));
                live.push((handle, Arc::clone(&ngx)));
                ngx
            }
        };
        Ok(Self {
            ngx: Arc::new(NgxInstance(ManuallyDrop::new(ngx))),
            gpu: gpu.clone(),
        })
    }

    /// The features NGX runs on the device.
    pub fn support(&self) -> Support {
        let _ngx = ngx_lock();
        self.ngx.0.0.support()
    }
}

/// An NGX feature on the SDK's device. Dropping it releases the feature once everything
/// submitted before the drop has completed.
struct Owned<T: 'static> {
    inner: Option<Locked<T>>,
    ngx: Arc<NgxInstance>,
    gpu: Device,
}

impl<T: 'static> Owned<T> {
    /// Records `before` and then `create` into a Render-queue list, submits it and waits.
    fn create(
        sdk: &DlssSdk,
        before: impl FnOnce(&mut CommandList<'_>),
        create: impl FnOnce(&raw::Ngx, vk::CommandBuffer) -> Result<T, DlssError>,
    ) -> Result<Self, DlssError> {
        let queue = sdk
            .gpu
            .queue(QueueKind::Render)
            .expect("the Render queue always exists");
        let mut list = queue.command_list()?;
        before(&mut list);
        let inner = {
            let cmd = list.vulkan_raw();
            let _ngx = ngx_lock();
            create(&sdk.ngx.0.0, cmd.buffer)?
        };
        let owned = Self {
            inner: Some(Locked(inner)),
            ngx: Arc::clone(&sdk.ngx),
            gpu: sdk.gpu.clone(),
        };
        let done = queue.submit(vec![list], &[])?;
        queue.wait(done, CREATE_TIMEOUT)?;
        Ok(owned)
    }

    fn get(&self) -> &T {
        &self.inner.as_ref().expect("released on drop only").0
    }

    /// The feature, and the raw buffer of `cmd`, which must record on the feature's device.
    fn record_on(&mut self, cmd: &mut CommandList<'_>, what: &str) -> (&mut T, vk::CommandBuffer) {
        let device = interop::raw_device(&self.gpu).device.handle();
        let raw_cmd = cmd.vulkan_raw();
        assert_eq!(
            raw_cmd.device.handle(),
            device,
            "{what} records on its SDK's device"
        );
        let buffer = raw_cmd.buffer;
        let inner = &mut self.inner.as_mut().expect("released on drop only").0;
        (inner, buffer)
    }
}

impl<T: 'static> Drop for Owned<T> {
    fn drop(&mut self) {
        let inner = self.inner.take();
        let ngx = Arc::clone(&self.ngx);
        interop::defer_after_submitted(&self.gpu, move || {
            {
                let _ngx = ngx_lock();
                // Locals drop in reverse order: the feature goes before the lock.
                let _feature = inner;
            }
            // Shutting NGX down takes the lock itself.
            drop(ngx);
        });
    }
}

/// Ray reconstruction inputs at render resolution and the output at output resolution.
/// Every texture is 2D with one mip and one layer, and has sampled or storage usage.
#[derive(Clone, Copy)]
pub struct RrInputs<'a> {
    /// Pre-exposed HDR radiance.
    pub color: &'a Texture,
    /// Radiance before the transparency layer; not bound by default.
    pub color_before_transparency: Option<&'a Texture>,
    /// Reverse-Z device depth.
    pub depth: &'a Texture,
    /// Unjittered motion, previous UV minus current UV.
    pub motion: &'a Texture,
    /// Diffuse albedo of the surface each pixel shows.
    pub diffuse_albedo: &'a Texture,
    /// Specular albedo of the surface each pixel shows.
    pub specular_albedo: &'a Texture,
    /// World-space normal in RGB, linear roughness in A.
    pub normal_roughness: &'a Texture,
    /// Motion of reflected surfaces, in the same units as [`Self::motion`].
    pub specular_motion: &'a Texture,
    /// Premultiplied color with coverage in alpha, composited after denoising.
    pub transparency: Option<&'a Texture>,
    /// How much of each pixel's radiance changed in ways the other guides don't show, such
    /// as depth of field.
    pub depth_of_field_guide: Option<&'a Texture>,
    /// One channel, -1 to 1: where positive, follow the frame over the history, that much;
    /// where negative, keep more history. Presets that take no responsivity mask ignore it.
    pub responsivity: Option<&'a Texture>,
    /// The denoised radiance, at output resolution.
    pub output: &'a Texture,
    /// Drops the history.
    pub reset: bool,
    /// From [`RayReconstruction::jitter`] for this frame.
    pub jitter: [f32; 2],
}

/// One ray reconstruction feature at a fixed render and output size.
///
/// Dropping it releases NGX's feature once everything submitted before the drop has
/// completed.
pub struct RayReconstruction(Owned<raw::RayReconstruction>);

impl RayReconstruction {
    /// Creates the feature. NGX's setup commands run on the Render queue, and this waits for
    /// them; call it on the Render queue's owner thread. `preset` is a
    /// `NVSDK_NGX_RayReconstruction_Hint_Render_Preset` value; `None` keeps NGX's default.
    pub fn new(
        sdk: &DlssSdk,
        output: [u32; 2],
        quality: Quality,
        preset: Option<u32>,
    ) -> Result<Self, DlssError> {
        Owned::create(
            sdk,
            |_| {},
            // SAFETY: `cmd` records on the Render queue of NGX's device. The feature is
            // released through the device's garbage list, after the GPU has finished every
            // submit before the drop and before NGX shuts down (it holds the instance).
            |ngx, cmd| unsafe { raw::RayReconstruction::new(ngx, cmd, output, quality, preset) },
        )
        .map(Self)
    }

    /// [`new`](Self::new) at `render`, with the upscaling mode nearest it, never DLAA. NVIDIA
    /// documents only the render sizes of the modes for ray reconstruction, so NGX may refuse
    /// others.
    pub fn with_render_size(
        sdk: &DlssSdk,
        render: [u32; 2],
        output: [u32; 2],
        preset: Option<u32>,
    ) -> Result<Self, DlssError> {
        Owned::create(
            sdk,
            |_| {},
            // SAFETY: as in `new`.
            |ngx, cmd| unsafe {
                raw::RayReconstruction::with_render_size(ngx, cmd, render, output, preset)
            },
        )
        .map(Self)
    }

    /// The mode the feature was created with.
    pub fn mode(&self) -> Mode {
        self.0.get().mode()
    }

    /// Render resolution, fixed for the feature's lifetime.
    pub fn render_size(&self) -> [u32; 2] {
        self.0.get().render_size()
    }

    /// Output resolution, fixed for the feature's lifetime.
    pub fn output_size(&self) -> [u32; 2] {
        self.0.get().output_size()
    }

    /// NGX's jitter offset for `frame`, in render pixels, each axis in [-0.5, 0.5). The
    /// projection places each pixel's sample at the pixel center minus this value on both
    /// axes, with y pointing down.
    pub fn jitter(&self, frame: u64) -> [f32; 2] {
        self.0.get().jitter(frame)
    }

    /// Texture LOD bias for the render resolution: `log2(render / output) - 1`.
    pub fn mip_bias(&self) -> f32 {
        self.0.get().mip_bias()
    }

    /// The preset NGX applied to this feature, read from `log`: [`raw::Ngx::take_log`] from
    /// before the feature was created.
    pub fn applied_preset(&self, log: &[String]) -> Option<char> {
        self.0.get().applied_preset(log)
    }

    /// Records the evaluation into `cmd`, a list on a compute-capable queue of the SDK's
    /// device. Inputs are at [`render_size`](Self::render_size), the output at
    /// [`output_size`](Self::output_size).
    pub fn record(
        &mut self,
        cmd: &mut CommandList<'_>,
        inputs: &RrInputs<'_>,
    ) -> Result<(), DlssError> {
        let opt = |t: Option<&Texture>, name| t.map(|t| image(t, name)).transpose();
        let color = image(inputs.color, "color")?;
        let depth = image(inputs.depth, "depth")?;
        let motion = image(inputs.motion, "motion")?;
        let diffuse = image(inputs.diffuse_albedo, "diffuse_albedo")?;
        let specular = image(inputs.specular_albedo, "specular_albedo")?;
        let normals = image(inputs.normal_roughness, "normal_roughness")?;
        let specular_motion = image(inputs.specular_motion, "specular_motion")?;
        let before = opt(
            inputs.color_before_transparency,
            "color_before_transparency",
        )?;
        let transparency = opt(inputs.transparency, "transparency")?;
        let dof = opt(inputs.depth_of_field_guide, "depth_of_field_guide")?;
        let responsivity = opt(inputs.responsivity, "responsivity")?;
        let output = image(inputs.output, "output")?;
        let raw_inputs = raw::RrInputs {
            color: &color,
            color_before_transparency: before.as_ref(),
            depth: &depth,
            motion: &motion,
            diffuse_albedo: &diffuse,
            specular_albedo: &specular,
            normal_roughness: &normals,
            specular_motion: &specular_motion,
            transparency: transparency.as_ref(),
            depth_of_field_guide: dof.as_ref(),
            responsivity: responsivity.as_ref(),
            output: &output,
            reset: inputs.reset,
            jitter: inputs.jitter,
        };
        let (rr, buffer) = self.0.record_on(cmd, "RR");
        let _ngx = ngx_lock();
        // SAFETY: `buffer` records on NGX's device, after the classic bind `vulkan_raw`
        // recorded. orr textures stay in GENERAL and are destroyed only after the work
        // submitted before their drop completes, so every image outlives this evaluation.
        unsafe { rr.record(buffer, &raw_inputs) }
    }
}

/// Super resolution inputs at render resolution and the output at output resolution. Every
/// texture is 2D with one mip and one layer, and has sampled or storage usage.
#[derive(Clone, Copy)]
pub struct SrInputs<'a> {
    /// HDR color, multiplied by [`Self::pre_exposure`].
    pub color: &'a Texture,
    /// Reverse-Z device depth.
    pub depth: &'a Texture,
    /// Unjittered motion, previous UV minus current UV.
    pub motion: &'a Texture,
    /// $1 \times 1$; its first channel is the exposure that brings `color / pre_exposure` to the
    /// range the tonemapper takes (mid gray near 0.18). `None` for color already exposed, such as
    /// display-linear color with 1.0 at paper white: the feature binds its own texture holding 1.
    /// Presets J and K read it; L meters the color itself.
    pub exposure: Option<&'a Texture>,
    /// The factor [`Self::color`] was multiplied by, which NGX divides out; 1 when it was not.
    pub pre_exposure: f32,
    /// The upscaled color, at output resolution.
    pub output: &'a Texture,
    /// Drops the history.
    pub reset: bool,
    /// From [`SuperResolution::jitter`] for this frame.
    pub jitter: [f32; 2],
}

/// One super resolution (or DLAA) feature at a fixed render and output size, for views
/// that are not path traced.
///
/// Dropping it releases NGX's feature once everything submitted before the drop has
/// completed.
pub struct SuperResolution {
    feature: Owned<raw::SuperResolution>,
    /// R32F $1 \times 1$ holding 1, bound when [`SrInputs::exposure`] is `None`.
    unit_exposure: Texture,
}

impl SuperResolution {
    /// Creates the feature, under the same rules as [`RayReconstruction::new`]. `preset` is a
    /// `NVSDK_NGX_DLSS_Hint_Render_Preset` value; `None` keeps NGX's default for `quality`.
    pub fn new(
        sdk: &DlssSdk,
        output: [u32; 2],
        quality: Quality,
        preset: Option<u32>,
    ) -> Result<Self, DlssError> {
        Self::create(
            sdk,
            // SAFETY: as in `RayReconstruction::new`.
            |ngx, cmd| unsafe { raw::SuperResolution::new(ngx, cmd, output, quality, preset) },
        )
    }

    /// [`new`](Self::new) at render size `render`, in the mode nearest it. NGX may refuse
    /// render sizes outside its modes' range.
    pub fn with_render_size(
        sdk: &DlssSdk,
        render: [u32; 2],
        output: [u32; 2],
        preset: Option<u32>,
    ) -> Result<Self, DlssError> {
        Self::create(
            sdk,
            // SAFETY: as in `RayReconstruction::new`.
            |ngx, cmd| unsafe {
                raw::SuperResolution::with_render_size(ngx, cmd, render, output, preset)
            },
        )
    }

    fn create(
        sdk: &DlssSdk,
        make: impl FnOnce(&raw::Ngx, vk::CommandBuffer) -> Result<raw::SuperResolution, DlssError>,
    ) -> Result<Self, DlssError> {
        let unit_exposure = sdk.gpu.create_texture(
            &TextureDesc::d2(Format::R32Float, 1, 1, TextureUsage::SAMPLED),
            TextureMemory::Dedicated,
            "dlss sr unit exposure",
        )?;
        let mut one =
            sdk.gpu
                .gpu_malloc::<f32>(MemoryKind::Upload, 1, "dlss sr unit exposure upload")?;
        one.as_mut_slice().expect("upload memory is mapped")[0] = 1.0;
        let fill = |list: &mut CommandList<'_>| {
            list.discard(&unit_exposure);
            list.copy_to_texture(
                &unit_exposure,
                &TextureRegion::whole_mip(unit_exposure.desc(), 0),
                one.gpu().cast(),
            );
            list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        };
        let feature = Owned::create(sdk, fill, make)?;
        Ok(Self {
            feature,
            unit_exposure,
        })
    }

    /// The mode the feature was created with.
    pub fn mode(&self) -> Mode {
        self.feature.get().mode()
    }

    /// Render resolution, fixed for the feature's lifetime.
    pub fn render_size(&self) -> [u32; 2] {
        self.feature.get().render_size()
    }

    /// Output resolution, fixed for the feature's lifetime.
    pub fn output_size(&self) -> [u32; 2] {
        self.feature.get().output_size()
    }

    /// NGX's jitter offset for `frame`, in render pixels, each axis in [-0.5, 0.5). The
    /// projection places each pixel's sample at the pixel center minus this value on both
    /// axes, with y pointing down.
    pub fn jitter(&self, frame: u64) -> [f32; 2] {
        self.feature.get().jitter(frame)
    }

    /// Texture LOD bias for the render resolution: `log2(render / output) - 1`.
    pub fn mip_bias(&self) -> f32 {
        self.feature.get().mip_bias()
    }

    /// The preset NGX applied to this feature, read from `log`: [`raw::Ngx::take_log`] from
    /// before the feature was created.
    pub fn applied_preset(&self, log: &[String]) -> Option<char> {
        self.feature.get().applied_preset(log)
    }

    /// Records the evaluation into `cmd`, a list on a compute-capable queue of the SDK's
    /// device. Inputs are at [`render_size`](Self::render_size), the output at
    /// [`output_size`](Self::output_size).
    pub fn record(
        &mut self,
        cmd: &mut CommandList<'_>,
        inputs: &SrInputs<'_>,
    ) -> Result<(), DlssError> {
        let color = image(inputs.color, "color")?;
        let depth = image(inputs.depth, "depth")?;
        let motion = image(inputs.motion, "motion")?;
        let exposure = image(inputs.exposure.unwrap_or(&self.unit_exposure), "exposure")?;
        assert!(
            exposure.extent == [1, 1],
            "the SR exposure texture is 1x1, not {:?}",
            exposure.extent
        );
        let output = image(inputs.output, "output")?;
        let raw_inputs = raw::SrInputs {
            color: &color,
            depth: &depth,
            motion: &motion,
            exposure: &exposure,
            pre_exposure: inputs.pre_exposure,
            output: &output,
            reset: inputs.reset,
            jitter: inputs.jitter,
        };
        let (sr, buffer) = self.feature.record_on(cmd, "SR");
        let _ngx = ngx_lock();
        // SAFETY: as in `RayReconstruction::record`. The unit exposure texture is dropped
        // with the feature, after the work submitted before the drop completes.
        unsafe { sr.record(buffer, &raw_inputs) }
    }
}

/// One frame generation evaluate on orr textures. Images are 2D with one mip and layer, and
/// have sampled or storage usage.
#[derive(Clone, Copy)]
pub struct FgInputs<'a> {
    /// Display-encoded, without UI, in the format and size the feature was made for.
    pub backbuffer: &'a Texture,
    /// Reverse-Z device depth at render resolution.
    pub depth: &'a Texture,
    /// Unjittered motion at render resolution, previous UV minus current UV.
    pub motion: &'a Texture,
    /// RGBA16F bidirectional distortion field, while a lens or hook warps the image.
    pub distortion: Option<&'a Texture>,
    /// This index's output, in the backbuffer's format and size.
    pub interpolated: &'a Texture,
    /// Host-readable; read it with [`FrameGeneration::interpolation_disabled`] once the
    /// evaluate has completed.
    pub disable_interpolation: Option<&'a Allocation<u32>>,
    /// The camera of the frame [`Self::backbuffer`] shows.
    pub camera: FgCamera,
    /// NGX's jitter of the guides, render pixels.
    pub jitter: [f32; 2],
    /// Scales [`Self::motion`] to render pixels: the render extent.
    pub mvec_scale: [f32; 2],
    /// The previous frame is unrelated to this one, as after a camera cut.
    pub reset: bool,
    /// Increases by one each rendered frame, with frame generation on or off.
    pub frame_id: u64,
    /// Menus and loading screens.
    pub not_rendering_scene: bool,
    /// Scales NGX's linearized depth, `1 / depth`; 1 is NGX's default.
    pub depth_scale: f32,
}

/// One frame generation feature for one backbuffer size and format.
///
/// Dropping it releases NGX's feature once everything submitted before the drop has
/// completed.
pub struct FrameGeneration {
    feature: Owned<raw::FrameGeneration>,
    hdr: bool,
    format: vk::Format,
}

impl FrameGeneration {
    /// Creates the feature for backbuffers like `backbuffer`; `hdr` when they hold PQ. NGX's
    /// setup commands run on the Render queue, and this waits for them; NGX may finish
    /// creating its resources on its own thread. Call it on the Render queue's owner
    /// thread.
    pub fn new(sdk: &DlssSdk, backbuffer: &Texture, hdr: bool) -> Result<Self, DlssError> {
        let h = interop::image_handles(backbuffer)?;
        let output = [h.extent.width, h.extent.height];
        let feature = Owned::create(
            sdk,
            |_| {},
            // SAFETY: as in `RayReconstruction::new`.
            |ngx, cmd| unsafe { raw::FrameGeneration::new(ngx, cmd, output, h.format) },
        )?;
        Ok(Self {
            feature,
            hdr,
            format: h.format,
        })
    }

    /// Records generated image `index` of `count` (1-based) into `cmd`, a list on a
    /// compute-capable queue of the SDK's device. Record every index in order each frame.
    pub fn record(
        &mut self,
        cmd: &mut CommandList<'_>,
        inputs: &FgInputs<'_>,
        index: u32,
        count: u32,
    ) -> Result<(), DlssError> {
        let backbuffer = image(inputs.backbuffer, "backbuffer")?;
        assert_eq!(
            backbuffer.format, self.format,
            "FG backbuffers keep the format the feature was made for"
        );
        let depth = image(inputs.depth, "depth")?;
        let motion = image(inputs.motion, "motion")?;
        let distortion = inputs
            .distortion
            .map(|t| image(t, "distortion"))
            .transpose()?;
        let interpolated = image(inputs.interpolated, "interpolated")?;
        let flag = inputs.disable_interpolation.map(|a| raw::Buffer {
            buffer: interop::buffer_handle(a),
            size: a.size(),
        });
        let raw_inputs = raw::FgInputs {
            backbuffer: &backbuffer,
            depth: &depth,
            motion: &motion,
            distortion: distortion.as_ref(),
            interpolated: &interpolated,
            disable_interpolation: flag,
            camera: &inputs.camera,
            jitter: inputs.jitter,
            mvec_scale: inputs.mvec_scale,
            reset: inputs.reset,
            frame_id: inputs.frame_id,
            not_rendering_scene: inputs.not_rendering_scene,
            hdr: self.hdr,
            depth_scale: inputs.depth_scale,
        };
        let (fg, buffer) = self.feature.record_on(cmd, "FG");
        let _ngx = ngx_lock();
        // SAFETY: `buffer` records on NGX's device, after the classic bind `vulkan_raw`
        // recorded. orr textures stay in GENERAL, and they and the flag buffer are destroyed
        // only after the work submitted before their drop completes.
        unsafe { fg.record(buffer, &raw_inputs, index, count) }
    }

    /// Whether NGX asked, through `flag`, that this frame's generated images not be shown.
    /// Read it once the evaluates that wrote it have completed; zero it before they run.
    pub fn interpolation_disabled(flag: &Allocation<u32>) -> bool {
        flag.as_slice()
            .and_then(|v| v.first())
            .is_some_and(|v| v & 0xff != 0)
    }
}

/// The raw image of a texture NGX reads or writes.
fn image(t: &Texture, name: &str) -> Result<raw::Image, DlssError> {
    let d = t.desc();
    assert!(
        d.mips == 1 && d.layers == 1 && d.extent[2] == 1,
        "NGX {name}: one 2D mip and layer, not {d:?}"
    );
    let h = interop::image_handles(t)?;
    Ok(raw::Image {
        image: h.image,
        view: h.view,
        format: h.format,
        extent: [h.extent.width, h.extent.height],
    })
}
