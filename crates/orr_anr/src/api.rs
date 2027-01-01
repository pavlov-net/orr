//! ANR's C interface, from its library loaded at run time.

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::PathBuf;
use std::ptr;
use std::sync::{Arc, OnceLock};

use lye::vk::{self, Handle as _};
use orr_gpu::Texture;
use orr_gpu::interop::{self, RawDevice};

use crate::sdk::{Kind, lock};
use crate::sys::*;
use crate::{AnrError, FgInputs, RrInputs, SrInputs, Support};

const LIBRARY: &str = if cfg!(windows) {
    "anr.dll"
} else {
    "libanr.so"
};

/// ANR's function table. The library is loaded once and never unloaded.
fn interface() -> Result<&'static AnrInterface, AnrError> {
    static INTERFACE: OnceLock<Result<AnrInterface, String>> = OnceLock::new();
    INTERFACE
        .get_or_init(load)
        .as_ref()
        .map_err(|e| AnrError::Library(e.clone()))
}

fn load() -> Result<AnrInterface, String> {
    let beside = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(PathBuf::from));
    let sdk = std::env::var_os("ANR_SDK")
        .filter(|s| !s.is_empty())
        .map(|sdk| PathBuf::from(sdk).join("bin"));
    let path = [beside, sdk]
        .into_iter()
        .flatten()
        .map(|dir| dir.join(LIBRARY))
        .find(|path| path.is_file())
        .ok_or_else(|| {
            format!("{LIBRARY} is neither beside the executable nor in the SDK at ANR_SDK")
        })?;
    let path = std::path::absolute(&path).unwrap_or(path);
    // SAFETY: the library is ANR's, whose initializers have no requirements.
    let library = unsafe { libloading::Library::new(&path) }
        .map_err(|e| format!("{}: {e}", path.display()))?;
    // SAFETY: the symbol has this type in ANR's header.
    let get = unsafe { library.get::<PFN_anrGetInterface>(b"anrGetInterface\0") }
        .map_err(|e| format!("{}: {e}", path.display()))?
        .ok_or("anrGetInterface is null")?;
    let mut table = AnrInterface {
        struct_size: size_of::<AnrInterface>() as u32,
        ..AnrInterface::default()
    };
    // SAFETY: `table` is live and names its size.
    let result = unsafe { get(API_VERSION, &raw mut table) };
    std::mem::forget(library);
    if result != AnrResult_ANR_RESULT_SUCCESS {
        return Err(format!("it refuses API version {API_VERSION:#x}: {result}"));
    }
    Ok(table)
}

/// `ANR_API_VERSION`, a macro bindgen can't evaluate.
const API_VERSION: u32 =
    (ANR_API_VERSION_MAJOR << 22) | (ANR_API_VERSION_MINOR << 12) | ANR_API_VERSION_PATCH;

/// A function of the table, which one of the version asked for fills.
macro_rules! call {
    ($table:expr, $name:ident ( $($arg:expr),* $(,)? )) => {
        ($table.$name.expect(concat!("ANR's table has ", stringify!($name))))($($arg),*)
    };
}

/// [`call!`], with the failure it returns as an error; `$context` may be null.
macro_rules! checked {
    ($table:expr, $context:expr, $name:ident ( $($arg:expr),* $(,)? )) => {{
        let result = call!($table, $name($($arg),*));
        check($table, $context, stringify!($name), result)
    }};
}

/// The error of a failed `call`; `context` may be null.
fn check(
    table: &AnrInterface,
    context: AnrContext,
    call: &'static str,
    result: AnrResult,
) -> Result<(), AnrError> {
    if result == AnrResult_ANR_RESULT_SUCCESS {
        return Ok(());
    }
    // SAFETY: both return static or context-owned strings, which nothing changes before they are
    // copied: the caller serializes calls.
    let (name, message) = unsafe {
        (
            text(call!(table, resultString(result))),
            text(call!(table, getLastError(context))),
        )
    };
    Err(AnrError::Call {
        call,
        result: name,
        message,
    })
}

/// # Safety
///
/// `s` is null or a live NUL-terminated string.
unsafe fn text(s: *const c_char) -> String {
    if s.is_null() {
        return String::new();
    }
    // SAFETY: forwarded from the caller.
    unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
}

unsafe extern "C" fn log_callback(level: AnrLogLevel, message: *const c_char, _user: *mut c_void) {
    // SAFETY: ANR passes a NUL-terminated string valid for the call.
    let message = unsafe { text(message) };
    let level = if level == AnrLogLevel_ANR_LOG_ERROR {
        log::Level::Error
    } else if level == AnrLogLevel_ANR_LOG_WARN {
        log::Level::Warn
    } else {
        log::Level::Debug
    };
    log::log!(target: "anr", level, "{}", message.trim_end());
}

/// The device extensions ANR has a use for.
pub(crate) fn extensions() -> Result<Vec<CString>, AnrError> {
    let table = interface()?;
    // Its null handles ask for every GPU's list.
    let query = AnrVulkanExtensionQuery {
        struct_size: size_of::<AnrVulkanExtensionQuery>() as u32,
        ..AnrVulkanExtensionQuery::default()
    };
    let mut list = AnrVulkanExtensionList {
        struct_size: size_of::<AnrVulkanExtensionList>() as u32,
        ..AnrVulkanExtensionList::default()
    };
    // SAFETY: both structs are live and name their size.
    unsafe {
        checked!(
            table,
            ptr::null_mut(),
            getRequiredVulkanExtensions(&raw const query, &raw mut list)
        )?;
    }
    let names = [
        (
            list.required_device_extensions,
            list.required_device_extension_count,
        ),
        (
            list.optional_device_extensions,
            list.optional_device_extension_count,
        ),
    ];
    Ok(names
        .into_iter()
        .flat_map(|(names, count)| {
            // SAFETY: ANR returned `count` strings at `names`.
            (0..count as usize).map(move |i| unsafe { CStr::from_ptr(*names.add(i)) }.to_owned())
        })
        .collect())
}

/// ANR initialized on one device.
pub(crate) struct Context {
    table: &'static AnrInterface,
    handle: AnrContext,
}

// SAFETY: ANR's handles have no thread affinity, and the SDK layer serializes calls on them.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

impl Context {
    /// # Safety
    ///
    /// The device outlives the context.
    pub(crate) unsafe fn new(device: &RawDevice<'_>) -> Result<Self, AnrError> {
        let table = interface()?;
        // ANR takes an extension it is told of to be on with all that builds on it, such as ray
        // tracing pipelines with `VK_KHR_ray_tracing_maintenance1`, so it is told of its own alone.
        let wanted = extensions()?;
        let extensions: Vec<_> = (device.extensions.iter())
            .filter(|e| wanted.contains(e))
            .map(|e| e.as_ptr())
            .collect();
        let desc = AnrInitDesc {
            struct_size: size_of::<AnrInitDesc>() as u32,
            api_version: API_VERSION,
            backend: AnrBackend_ANR_BACKEND_VULKAN,
            log_level: AnrLogLevel_ANR_LOG_INFO,
            log_callback: Some(log_callback),
            vk_instance: pointer(device.instance.handle()),
            vk_physical_device: pointer(device.physical_device),
            vk_device: pointer(device.device.handle()),
            vk_get_instance_proc_addr: device.entry.static_fn().get_instance_proc_addr
                as *mut c_void,
            vk_get_device_proc_addr: device.instance.fp_v1_0().get_device_proc_addr as *mut c_void,
            vk_device_extensions: extensions.as_ptr(),
            vk_device_extension_count: extensions.len() as u32,
            ..AnrInitDesc::default()
        };
        let mut handle = ptr::null_mut();
        // SAFETY: live handles; the strings outlive the call, and the device the context (caller).
        unsafe {
            checked!(
                table,
                ptr::null_mut(),
                init(&raw const desc, &raw mut handle)
            )?;
        }
        Ok(Self { table, handle })
    }

    pub(crate) fn support(&self) -> Support {
        let caps = |feature| {
            let mut caps = AnrFeatureCaps {
                struct_size: size_of::<AnrFeatureCaps>() as u32,
                ..AnrFeatureCaps::default()
            };
            // SAFETY: the context is live.
            let queried = unsafe {
                checked!(
                    self.table,
                    self.handle,
                    queryCapabilities(self.handle, feature, &raw mut caps)
                )
            };
            if let Err(e) = queried {
                log::warn!("{e}");
                return None;
            }
            // SAFETY: ANR writes NUL-terminated strings.
            let (path, reason) = unsafe {
                (
                    text(caps.selected_path.as_ptr()),
                    text(caps.reason.as_ptr()),
                )
            };
            log::debug!(
                "ANR feature {feature}: supported {}, path {path:?}, {reason:?}",
                caps.supported
            );
            (caps.supported != 0).then_some(caps)
        };
        let scale = |feature| caps(feature).map(|c| 1.0 / c.min_scale);
        Support {
            rr: scale(AnrFeature_ANR_FEATURE_RR),
            sr: scale(AnrFeature_ANR_FEATURE_SR),
            max_generated: caps(AnrFeature_ANR_FEATURE_FG).map_or(0, |c| c.max_generated_frames),
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        let _calls = lock();
        // SAFETY: its features hold it, so none is left.
        let done = unsafe { checked!(self.table, ptr::null_mut(), shutdown(self.handle)) };
        if let Err(e) = done {
            log::warn!("{e}");
        }
    }
}

/// An effect at a fixed render and output size.
pub(crate) struct Feature {
    context: Arc<Context>,
    handle: AnrFeatureHandle,
    kind: Kind,
}

// SAFETY: as for `Context`.
unsafe impl Send for Feature {}
// SAFETY: as for `Context`.
unsafe impl Sync for Feature {}

impl Feature {
    /// # Safety
    ///
    /// `cmd` records on the context's device and is submitted before a list that evaluates the
    /// feature. The feature is dropped once the GPU is done with every list it recorded into.
    pub(crate) unsafe fn new(
        context: &Arc<Context>,
        cmd: vk::CommandBuffer,
        kind: Kind,
        render: [u32; 2],
        output: [u32; 2],
    ) -> Result<Self, AnrError> {
        let mut desc = AnrCreateFeatureDesc {
            struct_size: size_of::<AnrCreateFeatureDesc>() as u32,
            command_list: pointer(cmd),
            render_size: extent(render),
            output_size: extent(output),
            // The header's defaults.
            sr: AnrSrCreateParams {
                default_near_plane: 0.1,
                default_far_plane: 10_000.0,
            },
            ..AnrCreateFeatureDesc::default()
        };
        let mut flags = AnrFeatureFlags_ANR_FLAG_MV_LOW_RES
            | AnrFeatureFlags_ANR_FLAG_DEPTH_INVERTED
            | AnrFeatureFlags_ANR_FLAG_DEPTH_INFINITE;
        match kind {
            Kind::Rr => {
                desc.feature = AnrFeature_ANR_FEATURE_RR;
                flags |=
                    AnrFeatureFlags_ANR_FLAG_IS_HDR | AnrFeatureFlags_ANR_FLAG_ROUGHNESS_PERCEPTUAL;
            }
            Kind::Sr => {
                desc.feature = AnrFeature_ANR_FEATURE_SR;
                flags |= AnrFeatureFlags_ANR_FLAG_IS_HDR;
            }
            Kind::Fg { format, hdr } => {
                desc.feature = AnrFeature_ANR_FEATURE_FG;
                desc.fg.backbuffer_format = format.as_raw() as u32;
                desc.fg.transfer = transfer(format, hdr);
                desc.fg.nits_per_unit = 80.0;
                desc.fg.max_generated_frames = ANR_MAX_GENERATED_FRAMES;
                desc.fg.cut_turn_degrees = 45.0;
                if desc.fg.transfer != AnrTransfer_ANR_TRANSFER_SRGB {
                    flags |= AnrFeatureFlags_ANR_FLAG_IS_HDR;
                }
            }
        }
        #[allow(clippy::unnecessary_cast, reason = "enums are signed for MSVC")]
        {
            desc.flags = flags as u32;
        }
        let mut handle = ptr::null_mut();
        // SAFETY: the context is live and `cmd` records on its device (caller).
        unsafe {
            checked!(
                context.table,
                context.handle,
                createFeature(context.handle, &raw const desc, &raw mut handle)
            )?;
        }
        Ok(Self {
            context: Arc::clone(context),
            handle,
            kind,
        })
    }

    /// # Safety
    ///
    /// `cmd` records on the context's device, and every texture lives until its commands have run,
    /// in `GENERAL`.
    pub(crate) unsafe fn rr(
        &self,
        cmd: vk::CommandBuffer,
        inputs: &RrInputs<'_>,
    ) -> Result<(), AnrError> {
        let desc = AnrRrEvalDesc {
            struct_size: size_of::<AnrRrEvalDesc>() as u32,
            base: AnrSrEvalDesc {
                color: image(inputs.color)?,
                depth: image(inputs.depth)?,
                output: image(inputs.output)?,
                jitter_offset: float2(inputs.jitter),
                pre_exposure: 1.0,
                camera_near: inputs.near,
                reset: inputs.reset.into(),
                ..base(inputs.motion)?
            },
            diffuse_albedo: image(inputs.diffuse_albedo)?,
            specular_albedo: image(inputs.specular_albedo)?,
            normals: image(inputs.normal_roughness)?,
            roughness_mode: AnrRoughnessMode_ANR_ROUGHNESS_PACKED,
            specular_motion_vectors: image(inputs.specular_motion)?,
            has_world_to_view: 1,
            world_to_view: matrix(inputs.view_from_world),
            has_view_to_clip: 1,
            view_to_clip: matrix(inputs.clip_from_view),
            ..AnrRrEvalDesc::default()
        };
        let context = &self.context;
        // SAFETY: live handles; the rest is the caller's.
        unsafe {
            checked!(
                context.table,
                context.handle,
                evaluateRr(context.handle, self.handle, pointer(cmd), &raw const desc)
            )
        }
    }

    /// # Safety
    ///
    /// As for [`Self::rr`].
    pub(crate) unsafe fn sr(
        &self,
        cmd: vk::CommandBuffer,
        inputs: &SrInputs<'_>,
        exposure: &Texture,
    ) -> Result<(), AnrError> {
        let desc = AnrSrEvalDesc {
            color: image(inputs.color)?,
            depth: image(inputs.depth)?,
            output: image(inputs.output)?,
            exposure: image(exposure)?,
            jitter_offset: float2(inputs.jitter),
            pre_exposure: inputs.pre_exposure,
            camera_near: inputs.near,
            reset: inputs.reset.into(),
            ..base(inputs.motion)?
        };
        let context = &self.context;
        // SAFETY: live handles; the rest is the caller's.
        unsafe {
            checked!(
                context.table,
                context.handle,
                evaluateSr(context.handle, self.handle, pointer(cmd), &raw const desc)
            )
        }
    }

    /// Generates image `index` of `count`, counted from 1.
    ///
    /// # Safety
    ///
    /// As for [`Self::rr`].
    pub(crate) unsafe fn fg(
        &self,
        cmd: vk::CommandBuffer,
        inputs: &FgInputs<'_>,
        index: u32,
        count: u32,
    ) -> Result<(), AnrError> {
        let Kind::Fg { format, hdr } = self.kind else {
            unreachable!("only frame generation evaluates it");
        };
        let backbuffer = image(inputs.backbuffer)?;
        assert_eq!(
            backbuffer.native_format,
            format.as_raw() as u32,
            "backbuffers keep the format frame generation was made for"
        );
        let flag = inputs.disable_interpolation.map(|flag| AnrResource {
            kind: AnrResourceKind_ANR_RESOURCE_VULKAN_BUFFER,
            native_handle_u64: interop::buffer_handle(flag).as_raw(),
            buffer_size: flag.size(),
            ..AnrResource::default()
        });
        let transfer = transfer(format, hdr);
        let camera = &inputs.camera;
        let desc = AnrFgEvalDesc {
            struct_size: size_of::<AnrFgEvalDesc>() as u32,
            backbuffer,
            depth: image(inputs.depth)?,
            motion_vectors: image(inputs.motion)?,
            output_interpolated: image(inputs.interpolated)?,
            output_disable_interpolation: flag.unwrap_or_default(),
            multi_frame_count: count,
            multi_frame_index: index,
            frame_id: inputs.frame_id,
            motion_scale: size(inputs.motion),
            jitter_offset: float2(inputs.jitter),
            camera_near: camera.near,
            camera_far: camera.far,
            transfer,
            is_hdr: (transfer != AnrTransfer_ANR_TRANSFER_SRGB).into(),
            depth_inverted: 1,
            depth_infinite: 1,
            reset: inputs.reset.into(),
            has_clip_matrices: 1,
            clip_to_prev_clip: matrix(camera.previous_clip_from_clip),
            prev_clip_to_clip: matrix(camera.clip_from_previous_clip),
            has_camera_basis: 1,
            camera_right: float3(camera.right),
            camera_up: float3(camera.up),
            camera_forward: float3(camera.forward),
            ..AnrFgEvalDesc::default()
        };
        let context = &self.context;
        // SAFETY: live handles; the rest is the caller's.
        unsafe {
            checked!(
                context.table,
                context.handle,
                evaluateFg(context.handle, self.handle, pointer(cmd), &raw const desc)
            )
        }
    }
}

impl Drop for Feature {
    fn drop(&mut self) {
        let _calls = lock();
        let context = &self.context;
        // SAFETY: the GPU is done with the feature (`Feature::new`).
        let done = unsafe {
            checked!(
                context.table,
                context.handle,
                destroyFeature(context.handle, self.handle)
            )
        };
        if let Err(e) = done {
            log::warn!("{e}");
        }
    }
}

/// What the inputs of ray reconstruction and super resolution share, with `motion` at render
/// resolution.
fn base(motion: &Texture) -> Result<AnrSrEvalDesc, AnrError> {
    Ok(AnrSrEvalDesc {
        struct_size: size_of::<AnrSrEvalDesc>() as u32,
        motion_vectors: image(motion)?,
        motion_scale: size(motion),
        exposure_scale: 1.0,
        ..AnrSrEvalDesc::default()
    })
}

/// How backbuffers of `format` encode light; `hdr` when they hold PQ.
fn transfer(format: vk::Format, hdr: bool) -> AnrTransfer {
    match format {
        vk::Format::R16G16B16A16_SFLOAT => AnrTransfer_ANR_TRANSFER_SCRGB,
        _ if hdr => AnrTransfer_ANR_TRANSFER_PQ,
        _ => AnrTransfer_ANR_TRANSFER_SRGB,
    }
}

/// A dispatchable Vulkan handle, or a null one, as ANR takes it.
fn pointer(handle: impl vk::Handle) -> *mut c_void {
    handle.as_raw() as usize as *mut c_void
}

fn image(texture: &Texture) -> Result<AnrResource, AnrError> {
    let handles = interop::image_handles(texture)?;
    Ok(AnrResource {
        kind: AnrResourceKind_ANR_RESOURCE_VULKAN_IMAGE,
        native_format: handles.format.as_raw() as u32,
        native_handle: ptr::null_mut(),
        native_handle_u64: handles.image.as_raw(),
        native_view_u64: handles.view.as_raw(),
        width: handles.extent.width,
        height: handles.extent.height,
        mip_level: 0,
        array_layer: 0,
        state_or_layout: vk::ImageLayout::GENERAL.as_raw() as u32,
        aspect_mask: handles.range.aspect_mask.as_raw(),
        buffer_size: 0,
    })
}

/// The pixels across and down `texture`, which its motion in UV is multiplied by.
fn size(texture: &Texture) -> AnrFloat2 {
    let [width, height, _] = texture.desc().extent;
    float2([width as f32, height as f32])
}

fn extent([width, height]: [u32; 2]) -> AnrExtent2D {
    AnrExtent2D { width, height }
}

fn float2([x, y]: [f32; 2]) -> AnrFloat2 {
    AnrFloat2 { x, y }
}

fn float3([x, y, z]: [f32; 3]) -> AnrFloat3 {
    AnrFloat3 { x, y, z }
}

/// The columns of a matrix that multiplies column vectors are the rows of the one that ANR
/// multiplies row vectors with.
fn matrix(columns: [[f32; 4]; 4]) -> AnrFloat4x4 {
    let mut m = [0.0; 16];
    m.copy_from_slice(columns.as_flattened());
    AnrFloat4x4 { m }
}
