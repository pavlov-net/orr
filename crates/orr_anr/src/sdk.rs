//! ANR on an orr_gpu device: device hooks, initialization, and its effects recorded into orr
//! command lists.

use std::cell::Cell;
use std::ffi::{CStr, CString};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use lye::vk::{self, TaggedStructure as _};
use orr_gpu::interop::{self, Features};
use orr_gpu::{
    Allocation, CommandList, Device, DeviceHooks, Format, Hazards, MemoryKind, QueueKind, Stages,
    Texture, TextureDesc, TextureMemory, TextureRegion, TextureUsage,
};

use crate::api::{self, Context};
use crate::{AnrError, Support};

/// Serializes the calls into ANR, which doesn't say that it is thread-safe.
static CALLS: Mutex<()> = Mutex::new(());

/// Held for each call into ANR. Dropping a [`Context`] or an [`api::Feature`] takes it.
pub(crate) fn lock() -> MutexGuard<'static, ()> {
    CALLS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// How long feature creation waits for its setup commands.
const CREATE_TIMEOUT: Duration = Duration::from_secs(30);

/// Those of ANR's extensions that orr doesn't enable itself and whose features are part of Vulkan.
const PLAIN_EXTENSIONS: [&CStr; 2] = [
    lye::khr::push_descriptor::NAME,
    lye::khr::_8bit_storage::NAME,
];

/// The [`DeviceHooks`] that add the device extensions and features ANR has a use for, where the GPU
/// has them.
#[derive(Default)]
pub struct AnrDeviceHooks {
    /// The device enables `VK_NV_cuda_kernel_launch`.
    cuda: Cell<bool>,
}

impl DeviceHooks for AnrDeviceHooks {
    fn device_extensions(
        &self,
        instance: &lye::Instance,
        adapter: vk::PhysicalDevice,
    ) -> Vec<CString> {
        let wanted = {
            let _calls = lock();
            api::extensions()
        }
        .unwrap_or_else(|e| {
            log::warn!("ANR's device extensions: {e}");
            Vec::new()
        });
        if wanted.is_empty() {
            return Vec::new();
        }
        // SAFETY: orr passes a physical device of `instance`.
        let offered = unsafe { instance.enumerate_device_extension_properties(adapter, None) }
            .unwrap_or_default();
        let usable = |name: &CStr| {
            wanted.iter().any(|w| w.as_c_str() == name)
                && (offered.iter()).any(|o| o.extension_name_as_c_str() == Ok(name))
        };
        let cuda = lye::nv::cuda_kernel_launch::NAME;
        self.cuda
            .set(usable(cuda) && launches_cuda(instance, adapter));
        (PLAIN_EXTENSIONS.into_iter().filter(|name| usable(name)))
            .chain(self.cuda.get().then_some(cuda))
            .map(CStr::to_owned)
            .collect()
    }

    fn device_features(&self, _adapter: vk::PhysicalDevice, features: &mut Features<'_>) {
        features.vulkan_1_4.push_descriptor = vk::TRUE;
        if self.cuda.get() {
            features.push(
                vk::PhysicalDeviceCudaKernelLaunchFeaturesNV::default()
                    .cuda_kernel_launch_features(true),
            );
        }
    }
}

fn launches_cuda(instance: &lye::Instance, adapter: vk::PhysicalDevice) -> bool {
    let mut cuda = vk::PhysicalDeviceCudaKernelLaunchFeaturesNV::default();
    let mut features = vk::PhysicalDeviceFeatures2::default().push(&mut cuda);
    // SAFETY: a query on a physical device of `instance` that offers the struct's extension.
    unsafe { instance.get_physical_device_features2(adapter, &mut features) };
    cuda.cuda_kernel_launch_features != vk::FALSE
}

/// ANR initialized on an orr_gpu device. Its calls are serialized across threads.
#[derive(Clone)]
pub struct AnrSdk {
    context: Arc<Context>,
    support: Support,
    gpu: Device,
}

impl AnrSdk {
    /// The hooks to create the device with. On a device made without them ANR runs its slower
    /// kernels.
    pub fn device_hooks() -> AnrDeviceHooks {
        AnrDeviceHooks::default()
    }

    /// Initializes ANR on `gpu`.
    pub fn new(gpu: &Device) -> Result<Self, AnrError> {
        let _calls = lock();
        // SAFETY: the SDK holds the device, and features release their share of the context through
        // the device's garbage list, which runs before the device is destroyed.
        let context = unsafe { Context::new(&interop::raw_device(gpu))? };
        Ok(Self {
            support: context.support(),
            context: Arc::new(context),
            gpu: gpu.clone(),
        })
    }

    /// What ANR runs on the device.
    pub fn support(&self) -> Support {
        self.support
    }
}

/// What an effect is made as.
#[derive(Clone, Copy)]
#[cfg_attr(not(anr), expect(dead_code, reason = "only ANR reads the fields"))]
pub(crate) enum Kind {
    Rr,
    Sr,
    Fg { format: vk::Format, hdr: bool },
}

/// An ANR feature on the SDK's device. Dropping it releases the feature once everything submitted
/// before the drop has completed.
struct Feature {
    inner: Option<api::Feature>,
    gpu: Device,
    render: [u32; 2],
    output: [u32; 2],
}

impl Feature {
    fn new(sdk: &AnrSdk, kind: Kind, render: [u32; 2], output: [u32; 2]) -> Result<Self, AnrError> {
        Self::with_setup(sdk, kind, render, output, |_| ())
    }

    /// [`Self::new`], with what `setup` records before ANR's own setup.
    fn with_setup(
        sdk: &AnrSdk,
        kind: Kind,
        render: [u32; 2],
        output: [u32; 2],
        setup: impl FnOnce(&mut CommandList<'_>),
    ) -> Result<Self, AnrError> {
        let queue = sdk
            .gpu
            .queue(QueueKind::Render)
            .expect("the Render queue always exists");
        let mut list = queue.command_list()?;
        list.label("anr create");
        setup(&mut list);
        let inner = {
            let cmd = list.vulkan_raw();
            let _calls = lock();
            // SAFETY: `cmd` records on the context's device and is submitted below, and `Drop`
            // releases the feature once the GPU is done with it.
            unsafe { api::Feature::new(&sdk.context, cmd.buffer, kind, render, output)? }
        };
        let feature = Self {
            inner: Some(inner),
            gpu: sdk.gpu.clone(),
            render,
            output,
        };
        let done = queue.submit(vec![list], &[])?;
        queue.wait(done, CREATE_TIMEOUT)?;
        Ok(feature)
    }

    /// Calls `evaluate` with the raw buffer of `cmd`, which must record on the feature's device.
    fn record(
        &mut self,
        cmd: &mut CommandList<'_>,
        evaluate: impl FnOnce(&api::Feature, vk::CommandBuffer) -> Result<(), AnrError>,
    ) -> Result<(), AnrError> {
        let cmd = cmd.vulkan_raw();
        assert_eq!(
            cmd.device.handle(),
            interop::raw_device(&self.gpu).device.handle(),
            "ANR records on its SDK's device"
        );
        let _calls = lock();
        evaluate(
            self.inner.as_ref().expect("released on drop only"),
            cmd.buffer,
        )
    }
}

impl Drop for Feature {
    fn drop(&mut self) {
        let inner = self.inner.take();
        interop::defer_after_submitted(&self.gpu, move || {
            let _released = inner;
        });
    }
}

/// Ray reconstruction inputs at render resolution and the output at output resolution. Every
/// texture is 2D with one mip and one layer, and has sampled or storage usage.
#[derive(Clone, Copy)]
pub struct RrInputs<'a> {
    /// HDR radiance. The units stay the same until [`Self::reset`].
    pub color: &'a Texture,
    /// Reverse-Z device depth, 0 at infinity.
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
    /// The denoised radiance, at output resolution.
    pub output: &'a Texture,
    /// The columns of the matrix that takes world space, about an origin that keeps still until
    /// [`Self::reset`], to the camera's.
    pub view_from_world: [[f32; 4]; 4],
    /// The columns of the unjittered projection matrix.
    pub clip_from_view: [[f32; 4]; 4],
    /// The near plane's distance.
    pub near: f32,
    /// The jitter in render pixels: a pixel's sample is at its center minus this, with y down.
    pub jitter: [f32; 2],
    /// Drops the history.
    pub reset: bool,
}

/// One view's ray reconstruction at a fixed render and output size.
///
/// Dropping it releases ANR's feature once everything submitted before the drop has completed.
pub struct RayReconstruction(Feature);

impl RayReconstruction {
    /// Creates the feature. ANR's setup commands run on the Render queue, and this waits for them;
    /// call it on the Render queue's owner thread.
    pub fn new(sdk: &AnrSdk, render: [u32; 2], output: [u32; 2]) -> Result<Self, AnrError> {
        Feature::new(sdk, Kind::Rr, render, output).map(Self)
    }

    /// Render resolution, fixed for the feature's lifetime.
    pub fn render_size(&self) -> [u32; 2] {
        self.0.render
    }

    /// Output resolution, fixed for the feature's lifetime.
    pub fn output_size(&self) -> [u32; 2] {
        self.0.output
    }

    /// Records the evaluation into `cmd`, a list on a compute-capable queue of the SDK's device.
    pub fn record(
        &mut self,
        cmd: &mut CommandList<'_>,
        inputs: &RrInputs<'_>,
    ) -> Result<(), AnrError> {
        // SAFETY: `Feature::record` checks the device. orr textures stay in GENERAL and are
        // destroyed only after the work submitted before their drop completes.
        (self.0).record(cmd, |feature, cmd| unsafe { feature.rr(cmd, inputs) })
    }
}

/// Super resolution inputs at render resolution and the output at output resolution. Every texture
/// is 2D with one mip and one layer, and has sampled or storage usage.
#[derive(Clone, Copy)]
pub struct SrInputs<'a> {
    /// HDR color, multiplied by [`Self::pre_exposure`].
    pub color: &'a Texture,
    /// Reverse-Z device depth, 0 at infinity.
    pub depth: &'a Texture,
    /// Unjittered motion, previous UV minus current UV.
    pub motion: &'a Texture,
    /// $1 \times 1$; its first channel is the exposure that brings `color / pre_exposure` to the
    /// range the tonemapper takes. `None` for color already exposed.
    pub exposure: Option<&'a Texture>,
    /// The factor [`Self::color`] was multiplied by; 1 when it was not.
    pub pre_exposure: f32,
    /// The near plane's distance.
    pub near: f32,
    /// The upscaled color, at output resolution.
    pub output: &'a Texture,
    /// The jitter in render pixels: a pixel's sample is at its center minus this, with y down.
    pub jitter: [f32; 2],
    /// Drops the history.
    pub reset: bool,
}

/// One view's super resolution, or anti-aliasing where both sizes are the same, for color that is
/// not path traced.
///
/// Dropping it releases ANR's feature once everything submitted before the drop has completed.
pub struct SuperResolution {
    feature: Feature,
    /// Holds 1, bound where [`SrInputs::exposure`] is `None`.
    unit_exposure: Texture,
}

impl SuperResolution {
    /// Creates the feature, as [`RayReconstruction::new`] does.
    pub fn new(sdk: &AnrSdk, render: [u32; 2], output: [u32; 2]) -> Result<Self, AnrError> {
        let unit_exposure = sdk.gpu.create_texture(
            &TextureDesc::d2(Format::R32Float, 1, 1, TextureUsage::SAMPLED),
            TextureMemory::Dedicated,
            "anr unit exposure",
        )?;
        let mut one = (sdk.gpu).gpu_malloc::<f32>(MemoryKind::Upload, 1, "anr unit exposure")?;
        one.as_mut_slice().expect("upload memory is mapped")[0] = 1.0;
        let feature = Feature::with_setup(sdk, Kind::Sr, render, output, |list| {
            list.discard(&unit_exposure);
            list.copy_to_texture(
                &unit_exposure,
                &TextureRegion::whole_mip(unit_exposure.desc(), 0),
                one.gpu().cast(),
            );
            list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        })?;
        Ok(Self {
            feature,
            unit_exposure,
        })
    }

    /// Render resolution, fixed for the feature's lifetime.
    pub fn render_size(&self) -> [u32; 2] {
        self.feature.render
    }

    /// Output resolution, fixed for the feature's lifetime.
    pub fn output_size(&self) -> [u32; 2] {
        self.feature.output
    }

    /// Records the evaluation into `cmd`, a list on a compute-capable queue of the SDK's device.
    pub fn record(
        &mut self,
        cmd: &mut CommandList<'_>,
        inputs: &SrInputs<'_>,
    ) -> Result<(), AnrError> {
        let exposure = inputs.exposure.unwrap_or(&self.unit_exposure);
        // SAFETY: as in `RayReconstruction::record`.
        (self.feature).record(cmd, |feature, cmd| unsafe {
            feature.sr(cmd, inputs, exposure)
        })
    }
}

/// The camera of a frame that frame generation continues from the previous one. Each matrix is its
/// columns.
#[derive(Clone, Copy, Debug)]
pub struct FgCamera {
    /// From this frame's clip space to the previous one's, both unjittered.
    pub previous_clip_from_clip: [[f32; 4]; 4],
    /// The inverse of [`Self::previous_clip_from_clip`].
    pub clip_from_previous_clip: [[f32; 4]; 4],
    /// The camera's right in world space.
    pub right: [f32; 3],
    /// The camera's up in world space.
    pub up: [f32; 3],
    /// Where the camera looks in world space.
    pub forward: [f32; 3],
    /// The near plane's distance.
    pub near: f32,
    /// The far plane's distance.
    pub far: f32,
}

/// One generated image's inputs. Images are 2D with one mip and layer, and have sampled or storage
/// usage.
#[derive(Clone, Copy)]
pub struct FgInputs<'a> {
    /// Display-encoded, without UI, in the format and size the feature was made for.
    pub backbuffer: &'a Texture,
    /// Reverse-Z device depth at render resolution, 0 at infinity.
    pub depth: &'a Texture,
    /// Unjittered motion at render resolution, previous UV minus current UV.
    pub motion: &'a Texture,
    /// The generated image, in the backbuffer's format and size.
    pub interpolated: &'a Texture,
    /// Host-readable; read it with [`FrameGeneration::interpolation_disabled`] once the evaluate has
    /// completed.
    pub disable_interpolation: Option<&'a Allocation<u32>>,
    /// The camera of the frame [`Self::backbuffer`] shows.
    pub camera: FgCamera,
    /// The jitter of the depth, in render pixels.
    pub jitter: [f32; 2],
    /// The previous frame is unrelated to this one, as after a camera cut.
    pub reset: bool,
    /// Increases by one each rendered frame.
    pub frame_id: u64,
}

/// Frame generation for one backbuffer size and format.
///
/// Dropping it releases ANR's feature once everything submitted before the drop has completed.
pub struct FrameGeneration(Feature);

impl FrameGeneration {
    /// Creates the feature for backbuffers like `backbuffer`, as [`RayReconstruction::new`] does;
    /// `hdr` when they hold PQ.
    pub fn new(sdk: &AnrSdk, backbuffer: &Texture, hdr: bool) -> Result<Self, AnrError> {
        let handles = interop::image_handles(backbuffer)?;
        let format = handles.format;
        let output = [handles.extent.width, handles.extent.height];
        Feature::new(sdk, Kind::Fg { format, hdr }, [0, 0], output).map(Self)
    }

    /// Records generated image `index` of `count` (1-based) into `cmd`, a list on a compute-capable
    /// queue of the SDK's device. Record every index in order each frame.
    pub fn record(
        &mut self,
        cmd: &mut CommandList<'_>,
        inputs: &FgInputs<'_>,
        index: u32,
        count: u32,
    ) -> Result<(), AnrError> {
        // SAFETY: as in `RayReconstruction::record`; the flag's buffer is destroyed as textures are.
        (self.0).record(cmd, |feature, cmd| unsafe {
            feature.fg(cmd, inputs, index, count)
        })
    }

    /// Whether ANR asked, through `flag`, that this frame's generated images not be shown. Read it
    /// once the evaluates that wrote it have completed; zero it before they run.
    pub fn interpolation_disabled(flag: &Allocation<u32>) -> bool {
        (flag.as_slice().and_then(|v| v.first())).is_some_and(|&v| v != 0)
    }
}
