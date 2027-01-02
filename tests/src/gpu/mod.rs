//! The device the GPU test areas share, and helpers on it. A test fails if the validation
//! layer, when the environment enables it, reports anything.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use orr_gpu::{
    Allocation, ClassicAs, ClassicBuild, ClassicDesc, ClassicGeometry, ClassicInstance,
    ClassicKind, CommandList, CompileThreads, ComputePipeline, Device, DeviceDesc, DeviceHooks,
    Diagnostics, Format, GpuPtr, Hazards, ImageSlot, InstanceFlags, LatencyMarker, LatencyTimings,
    LowLatency, MemoryKind, OutputFormat, PipelineJobs, Queue, QueueKind, QueueRequest,
    RayPipeline, RayPipelineDesc, RayPipelineFlags, RtasFlags, ShaderModule, ShaderRecord,
    ShaderStage, SpecData, Stages, SwapchainFrame, Texture, TextureDesc, TextureKind,
    TextureMemory, TextureRegion, TextureUsage, TimelinePoint,
};
use orr_shaders::bytemuck::Pod;

pub mod clusters;
pub mod window;

pub mod shaders {
    include!(concat!(env!("OUT_DIR"), "/gpu/orr_shaders.rs"));
}

/// Logs info and above to stderr, with `RUST_LOG` adding to or overriding that.
pub fn log_to_stderr() {
    let _ = env_logger::Builder::new()
        .parse_filters("info")
        .parse_default_env()
        .is_test(true)
        .try_init();
}

/// Runs `tests` on this thread, for targets without a harness, taking the libtest arguments
/// the runner passes ([`crate::libtest::Args`]).
///
/// The tests open windows, so without a display ([`window::available`]) they are skipped.
#[expect(clippy::print_stdout, reason = "libtest lists tests on stdout")]
pub fn run_on_main_thread(tests: &[(&str, fn())]) {
    let args = crate::libtest::Args::from_env();
    for &(name, test) in tests {
        if !args.takes_name(name) {
            continue;
        }
        if args.list {
            println!("{name}: test");
        } else {
            if !window::available() {
                log::warn!("no display to open a window on; {name} skipped");
                continue;
            }
            log::info!("{name}");
            test();
        }
    }
}

/// The shared device, and whether it links ray pipelines statically.
static DEVICE: OnceLock<(Device, bool)> = OnceLock::new();

/// The shared device: every queue kind, with the validation and diagnostics the environment asks
/// for ([`DeviceDesc::from_env`]).
pub fn device() -> &'static Device {
    &DEVICE
        .get_or_init(|| (new_device(None, false, &[]).expect("device"), false))
        .0
}

/// The shared device created with `diagnostics`, for test binaries that need them; the
/// first call in a process decides.
pub fn device_with(diagnostics: Diagnostics<'static>) -> &'static Device {
    &DEVICE
        .get_or_init(|| {
            (
                new_device(Some(diagnostics), false, &[]).expect("device"),
                false,
            )
        })
        .0
}

/// Makes each pipeline at its first use.
pub fn at_first_use(device: &Device) -> PipelineJobs {
    PipelineJobs::new(device, drop)
}

/// [`device`] with [`DeviceDesc::static_ray_linking`] set, for a test binary that runs the
/// ray pipeline tests that way. Panics if the process created its device without it.
pub fn device_static_ray_linking() -> &'static Device {
    let (device, linked) =
        DEVICE.get_or_init(|| (new_device(None, true, &[]).expect("device"), true));
    assert!(
        *linked,
        "the shared device was created before the first call to device_static_ray_linking"
    );
    device
}

/// A device like [`device`] with `hooks`, which an SDK needs, for the caller alone.
pub fn device_with_hooks(hooks: &[&dyn DeviceHooks]) -> Result<Device, String> {
    new_device(None, false, hooks)
}

/// `diagnostics` stand in for the environment's.
fn new_device(
    diagnostics: Option<Diagnostics<'static>>,
    static_ray_linking: bool,
    hooks: &[&dyn DeviceHooks],
) -> Result<Device, String> {
    log_to_stderr();
    // `bazel test` names the stores test executables share, of pipelines on Metal alone, and
    // `xtask compiles` reads what each one compiled.
    let store = std::env::var_os("ORR_TEST_PIPELINE_STORE").map(std::path::PathBuf::from);
    let kernels = std::env::var_os("ORR_KERNEL_STORE").map(std::path::PathBuf::from);
    let (age, bytes) = (test_util::dirs::STORE_AGE, test_util::dirs::STORE_BYTES);
    if let Some(dir) = &store
        && let Err(e) = orr_gpu::trim_pipeline_store(dir, age, bytes)
    {
        log::warn!("{} not trimmed: {e}", dir.display());
    }
    if let Some(dir) = &kernels
        && let Err(e) = orr_gpu::trim_kernel_store(dir, age, bytes)
    {
        log::warn!("{} not trimmed: {e}", dir.display());
    }
    let records = test_util::dirs::compile_records();
    let asked = DeviceDesc::from_env().map_err(|e| e.to_string())?;
    let desc = DeviceDesc {
        name: "tests",
        diagnostics: diagnostics.unwrap_or(asked.diagnostics),
        pipeline_store: store.as_deref(),
        compile_records: records.as_deref(),
        queues: QueueRequest {
            render_compute: true,
            async_compute: true,
            copy: true,
            present: true,
        },
        static_ray_linking,
        hooks,
        ..asked
    };
    Device::new(&desc).map_err(|e| format!("device: {e}"))
}

/// One test of a program at a time, for tests that measure what the whole process holds or does.
pub fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Submits `list` on the render queue and waits for it.
pub fn run(list: CommandList<'_>) -> TimelinePoint {
    let point = render().submit(vec![list], &[]).expect("submit");
    wait(point);
    point
}

/// Waits for `point` of the render queue.
#[track_caller]
pub fn wait(point: TimelinePoint) {
    wait_on(device(), point);
}

/// [`wait`] on device `d`.
#[track_caller]
pub fn wait_on(d: &Device, point: TimelinePoint) {
    d.queue(QueueKind::Render)
        .unwrap()
        .wait_while_completing(point, d.caps().patience())
        .expect("wait");
}

/// How long to wait for work the shared device should finish.
pub fn patience() -> Duration {
    device().caps().patience()
}

/// How long to wait for a scene's loads, which on a software device wait for its shaders' compiles.
pub fn load_patience() -> Duration {
    Duration::from_secs(if on_cpu() { 900 } else { 120 })
}

/// `cond`; when false, logs one line saying the calling test is skipped because of `why`.
pub fn require(cond: bool, why: &str) -> bool {
    if !cond {
        log::warn!("skipped on {}: {why}", device().caps().device_name);
    }
    cond
}

/// Whether the shared device goes on while a host timeline holds some of its work, which lavapipe
/// does not: all its queues are one, and it reads a pass's timings only once every submit has run.
pub fn can_hold_work() -> bool {
    require(!on_cpu(), "held work holds the whole device")
}

/// Whether cooked textures stream on the shared device: the mip tail of its sparse images starts
/// where the cook's does. Lavapipe's sparse images have none, so scenes there load textures whole.
pub fn streams_textures() -> bool {
    let desc = TextureDesc {
        kind: TextureKind::D2,
        format: Format::Rgba8Unorm,
        extent: [256, 256, 1],
        mips: 9,
        layers: 1,
        usage: TextureUsage::SAMPLED,
    };
    let texture = device().create_texture(&desc, TextureMemory::Sparse, "mip tail probe");
    let tail = texture.unwrap().sparse_layout().unwrap().tail_first_mip;
    require(tail < desc.mips, "its sparse images have no mip tail")
}

/// Whether the shared device is lavapipe, which runs on the CPU.
pub fn on_cpu() -> bool {
    device().caps().cpu
}

/// Whether `ORR_GPU_EXPECT_FAULT=1` is set, which a test that loses or hangs the device on
/// purpose needs; when not, logs one line saying the calling test is skipped. Call it before
/// creating the device.
pub fn fault_allowed() -> bool {
    let allowed = std::env::var_os("ORR_GPU_EXPECT_FAULT").is_some_and(|v| v == "1");
    if !allowed {
        log_to_stderr();
        log::warn!(
            "skipped: loses or hangs the device on purpose; set ORR_GPU_EXPECT_FAULT=1 to run it"
        );
    }
    allowed
}

/// Fails the calling test if the validation layer has reported anything.
#[track_caller]
pub fn assert_clean() {
    assert_clean_on(device());
}

/// [`assert_clean`] on device `d`.
#[track_caller]
pub fn assert_clean_on(d: &Device) {
    assert_eq!(
        d.validation_messages(),
        0,
        "validation messages (see the log)"
    );
}

/// Upload memory holding `values`.
pub fn upload<T: Pod>(values: &[T], name: &str) -> Allocation<T> {
    let mut a = device()
        .gpu_malloc::<T>(MemoryKind::Upload, values.len() as u64, name)
        .unwrap();
    a.as_mut_slice().unwrap().copy_from_slice(values);
    a
}

/// Readback memory for `count` values.
pub fn readback<T: Pod>(count: u64, name: &str) -> Allocation<T> {
    device()
        .gpu_malloc::<T>(MemoryKind::Readback, count, name)
        .unwrap()
}

/// Copies `count` values at `src` back to the CPU, after all work submitted so far.
pub fn read_buffer<T: Pod>(src: GpuPtr<T>, count: u64) -> Vec<T> {
    read_buffer_on(device(), src, count)
}

/// [`read_buffer`] on device `d`.
pub fn read_buffer_on<T: Pod>(d: &Device, src: GpuPtr<T>, count: u64) -> Vec<T> {
    assert!(src != GpuPtr::NULL, "nothing is resident at address 0");
    read_on(d, count, |list, out| {
        list.copy(out.gpu().cast(), src.cast(), out.size());
    })
}

/// Copies `region` of `t` back to the CPU, tightly packed, after all work submitted so far.
pub fn read_texture(t: &Texture, region: &TextureRegion) -> Vec<u8> {
    read_texture_on(device(), t, region)
}

/// [`read_texture`] on device `d`.
pub fn read_texture_on(d: &Device, t: &Texture, region: &TextureRegion) -> Vec<u8> {
    read_on(d, region.bytes(t.desc().format), |list, out| {
        list.copy_from_texture(out.gpu(), t, region);
    })
}

/// The `count` values `copy` records a copy of, on device `d`.
fn read_on<T: Pod>(
    d: &Device,
    count: u64,
    copy: impl FnOnce(&mut CommandList<'_>, &Allocation<T>),
) -> Vec<T> {
    let out = d
        .gpu_malloc::<T>(MemoryKind::Readback, count, "test readback")
        .unwrap();
    let render = d.queue(QueueKind::Render).unwrap();
    let mut list = render.command_list().unwrap();
    list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
    copy(&mut list, &out);
    list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
    wait_on(d, render.submit(vec![list], &[]).unwrap());
    out.as_slice().unwrap().to_vec()
}

/// The compute pipeline of `module`'s `entry`.
pub fn pipeline(module: &'static ShaderModule, entry: &str) -> ComputePipeline {
    let stage = ShaderStage::new(device(), module, entry, SpecData::default()).unwrap();
    device()
        .create_compute_pipeline(&stage, module.name)
        .unwrap()
}

/// Runs `groups` workgroups of `module`'s `entry` after all work submitted so far, and waits for
/// them.
pub fn dispatch<R>(module: &'static ShaderModule, entry: &str, root: GpuPtr<R>, groups: u32) {
    let kernel = pipeline(module, entry);
    let mut list = render().command_list().unwrap();
    list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
    list.dispatch(&kernel, root, [groups, 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    run(list);
}

/// A ray tracing pipeline of the raygen `stage` alone, compiled on the calling thread.
pub fn raygen_pipeline(
    d: &Device,
    stage: &ShaderStage<'_>,
    name: &str,
) -> Result<RayPipeline, orr_gpu::Error> {
    d.create_ray_pipeline(
        &RayPipelineDesc {
            stages: std::slice::from_ref(stage),
            raygens: &[ShaderRecord::new(0).into()],
            misses: &[],
            hit_groups: &[],
            callables: &[],
            max_recursion: 0,
            flags: RayPipelineFlags::empty(),
            threads: CompileThreads::Spawned(1),
        },
        name,
    )
}

/// The render queue.
pub fn render() -> &'static Queue {
    device().queue(QueueKind::Render).unwrap()
}

/// One triangle in the unit square, in a BLAS under one instance of a classic TLAS.
pub struct Scene {
    pub tlas: ClassicAs,
    _blas: ClassicAs,
    _blocks: Vec<Allocation<u8>>,
}

/// The custom index of the scene's one instance.
pub const CUSTOM_INDEX: u32 = 7;

/// Builds the scene on the render queue and waits for it.
pub fn triangle_scene() -> Scene {
    let d = device();
    let positions = upload(
        &[[0.1f32, 0.1, 0.0], [0.9, 0.1, 0.0], [0.1, 0.9, 0.0]],
        "triangle",
    );
    let blas_desc = ClassicDesc {
        kind: ClassicKind::Blas,
        flags: RtasFlags::FAST_TRACE,
        geometry: ClassicGeometry::Triangles {
            positions: positions.gpu(),
            vertex_count: 3,
            indices: GpuPtr::NULL,
            triangle_count: 1,
            opaque: true,
        },
    };
    let blas_sizes = d.classic_sizes(&blas_desc);
    let blas_block = d
        .gpu_malloc::<u8>(MemoryKind::DeviceLocal, blas_sizes.result_max, "blas")
        .unwrap();
    let blas_scratch = d
        .gpu_malloc::<u8>(MemoryKind::DeviceLocal, blas_sizes.scratch, "blas scratch")
        .unwrap();
    let blas = d
        .create_classic_as(ClassicKind::Blas, blas_sizes.result_max, &blas_block, 0)
        .unwrap();
    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
    let instance = ClassicInstance::new(
        identity,
        CUSTOM_INDEX,
        0xff,
        InstanceFlags::CULL_DISABLE,
        blas.address(),
    );
    let instances = upload(&[instance], "instances");
    let tlas_desc = ClassicDesc {
        kind: ClassicKind::Tlas,
        flags: RtasFlags::FAST_TRACE,
        geometry: ClassicGeometry::Instances {
            records: instances.gpu().address(),
            capacity: 1,
        },
    };
    let tlas_sizes = d.classic_sizes(&tlas_desc);
    let tlas_block = d
        .gpu_malloc::<u8>(MemoryKind::DeviceLocal, tlas_sizes.result_max, "tlas")
        .unwrap();
    let tlas_scratch = d
        .gpu_malloc::<u8>(MemoryKind::DeviceLocal, tlas_sizes.scratch, "tlas scratch")
        .unwrap();
    let tlas = d
        .create_classic_as(ClassicKind::Tlas, tlas_sizes.result_max, &tlas_block, 0)
        .unwrap();
    let mut list = render().command_list().unwrap();
    list.build_classic(&ClassicBuild {
        desc: &blas_desc,
        dst: &blas,
        scratch: blas_scratch.gpu().address(),
    });
    list.build_classic(&ClassicBuild {
        desc: &tlas_desc,
        dst: &tlas,
        scratch: tlas_scratch.gpu().address(),
    });
    run(list);
    Scene {
        tlas,
        _blas: blas,
        _blocks: vec![blas_block, tlas_block],
    }
}

/// Records the swapchain test card into `frame`'s image, with its root in `device`'s upload
/// memory. Keep the root until the list is submitted.
pub fn fill_frame<'q>(
    device: &Device,
    queue: &'q Queue,
    fill: &ComputePipeline,
    frame: &SwapchainFrame,
    frame_no: u32,
) -> (CommandList<'q>, Allocation<shaders::swapchain_fill::Root>) {
    let [width, height] = frame.extent();
    let encoding = match frame.format() {
        OutputFormat::Sdr => 0,
        OutputFormat::Hdr10Pq => 1,
        OutputFormat::ScRgb => 2,
    };
    let mut root = device
        .gpu_malloc::<shaders::swapchain_fill::Root>(MemoryKind::Upload, 1, "swapchain fill root")
        .unwrap();
    root.as_mut_slice()
        .unwrap()
        .copy_from_slice(&[shaders::swapchain_fill::Root {
            target: frame.storage(),
            width,
            height,
            encoding,
            frame: frame_no,
            paper_white_nits: 200.0,
            pad0: 0,
            pad1: 0,
        }]);
    let mut list = queue.command_list().unwrap();
    list.dispatch(fill, root.gpu(), [width.div_ceil(8), height.div_ceil(8), 1]);
    (list, root)
}

/// The markers of each frame id since [`watch_latency_markers`], in call order.
static LATENCY_MARKERS: Mutex<BTreeMap<u64, Vec<LatencyMarker>>> = Mutex::new(BTreeMap::new());

/// Records every marker of `latency` for [`check_latency_reports`], from now on.
pub fn watch_latency_markers(latency: &LowLatency) {
    LATENCY_MARKERS.lock().unwrap().clear();
    latency.set_marker_hook(Some(|id, marker| {
        LATENCY_MARKERS
            .lock()
            .unwrap()
            .entry(id)
            .or_default()
            .push(marker);
    }));
}

/// Asserts that every frame id up to `frames` has a latency report with every marker of the
/// render and present threads and a GPU span, and that [`watch_latency_markers`] saw those
/// markers set in order. Order is checked on the calls because the driver's clock steps
/// back, by up to a millisecond under load, so a report's times can cross. The first frames
/// run before the driver's history fills and the last are in flight. 621.01 never reports
/// ids that are multiples of 128.
pub fn check_latency_reports(reports: &BTreeMap<u64, LatencyTimings>, frames: u64) {
    use LatencyMarker::{
        PresentEnd, PresentStart, RenderSubmitEnd, RenderSubmitStart, SimulationEnd,
        SimulationStart,
    };
    let markers = LATENCY_MARKERS.lock().unwrap();
    for id in (64..frames - 64).filter(|id| !id.is_multiple_of(128)) {
        let t = reports
            .get(&id)
            .unwrap_or_else(|| panic!("no latency report for frame {id}"));
        let times = [
            t.simulation_start,
            t.simulation_end,
            t.render_submit_start,
            t.render_submit_end,
            t.present_start,
            t.present_end,
        ];
        assert!(
            times.iter().all(|&v| v != 0),
            "frame {id}: a marker is missing: {t:?}"
        );
        assert!(
            t.gpu_render_start != 0 && t.gpu_render_end != 0,
            "frame {id}: no GPU span: {t:?}"
        );
        assert_eq!(
            markers.get(&id).map(Vec::as_slice),
            Some(
                &[
                    SimulationStart,
                    SimulationEnd,
                    RenderSubmitStart,
                    RenderSubmitEnd,
                    PresentStart,
                    PresentEnd,
                ][..]
            ),
            "frame {id}: markers out of order"
        );
    }
}

/// Waits until `done`; fails with `what` where that takes too long.
pub fn eventually(done: impl Fn() -> bool, what: &str) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < load_patience(), "{what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// An RGBA32F texture and a sampled view of it.
pub struct TestTexture {
    pub slot: ImageSlot,
    _texture: Texture,
}

/// A `width` x `height` texture holding `texels`, row-major.
pub fn texture(width: u32, height: u32, texels: &[[f32; 4]], name: &str) -> TestTexture {
    let desc = TextureDesc::d2(Format::Rgba32Float, width, height, TextureUsage::SAMPLED);
    let texture = device()
        .create_texture(&desc, TextureMemory::Dedicated, name)
        .unwrap();
    let staging = upload(texels, name);
    let mut list = render().command_list().unwrap();
    list.discard(&texture);
    list.copy_to_texture(
        &texture,
        &TextureRegion::whole_mip(&desc, 0),
        staging.gpu().cast(),
    );
    list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
    run(list);
    TestTexture {
        slot: ImageSlot::new(device(), &texture).unwrap(),
        _texture: texture,
    }
}
