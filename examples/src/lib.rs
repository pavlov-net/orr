//! Code orr's examples share: the device, a window, command-line options and headless
//! captures, and the examples' kernels.

#![allow(missing_docs, reason = "not an API")]

use std::ffi::OsStr;
use std::io::{self, Write};
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
#[cfg(feature = "nsight-perf")]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use orr::gpu::{Allocation, Device, DeviceDesc, DeviceHooks, KernelSet, QueueRequest};
use orr::lighting::TracedKind;
use orr::math::Vec2;
#[cfg(all(feature = "anr", not(target_vendor = "apple")))]
use orr::output::anr::AnrSdk;
#[cfg(all(feature = "dlss", not(target_vendor = "apple")))]
use orr::output::dlss::DlssSdk;
#[cfg(all(feature = "dlss", not(target_vendor = "apple")))]
use orr::output::dlss::Uuid;
use orr::output::{
    Display, Exposure, FrameGenerationMode, OutputDebug, Reconstruction, Screenshot, Srgb8Image,
    UpscaleMode, UpscaleQuality, ViewOutput, ev100_from_exposure,
};
use orr::pack::{Archive, AssetId, Class, Entry};
use orr::scene::{FrameTime, Lens, LoadState, Loading, MountId, PackSource, Wind};
use orr::{FrameDesc, Renderer};
use orr_cook::CookOptions;
use orr_terrain::grass::SiteData;
use orr_terrain::ground::{LandData, Relief};
#[cfg(all(feature = "oidn", not(target_vendor = "apple")))]
use test_util::denoiser::oidn_weights;
use test_util::denoiser::{self, Denoiser};
// Only an example uses it, and Cargo's unused_dependencies lint doesn't look at examples.
#[cfg(feature = "jolt")]
use orr_jolt as _;

use crate::film::Record;
use crate::shaders::types::{ForestLand, Meadow, Mountains};

pub mod creature;
pub mod environment;
pub mod fetch;
pub mod field;
pub mod film;
pub mod fly;
pub mod grade;
pub mod made_up_tree;
pub mod mesh;
pub mod overlay;
pub mod path;
pub mod perf;
pub mod planet;
pub mod quality;
pub mod scene;
pub mod sea;
pub mod speedtree;
pub mod sun_shade;
pub mod town;
pub mod vegetation;
pub mod weather;
pub mod window;

/// mimalloc, as in the `orr_cook` command: many examples cook what they show.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// The examples' compiled kernels and the Rust types of their Slang structs.
pub mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}

/// orr's kernels with `AtmosphereSky` linked as the environment and `AtmosphereMedium` as the
/// medium.
pub mod linked {
    include!(concat!(env!("OUT_DIR"), "/linked/orr_kernels.rs"));
}

/// [`linked`]'s kernels with matte gray opaque surfaces under the same light.
pub mod linked_clay {
    include!(concat!(env!("OUT_DIR"), "/linked_clay/orr_kernels.rs"));
}

/// The atmosphere with the scene's materials or matte gray clay.
pub fn sky_kernels(clay: bool) -> &'static KernelSet {
    if clay {
        &linked_clay::KERNELS
    } else {
        &linked::KERNELS
    }
}

/// Leaves the traced values at unit exposure. Only the white-sky image takes the tone mapper.
pub fn traced_output(kind: TracedKind) -> ViewOutput {
    ViewOutput {
        exposure: Exposure::Manual {
            ev100: ev100_from_exposure(1.0),
        },
        reconstruction: Reconstruction::Off,
        debug: if kind == TracedKind::Lit {
            OutputDebug::None
        } else {
            OutputDebug::Linear
        },
        ..ViewOutput::default()
    }
}

/// orr's kernels with `CloudySky` linked as the environment and `CloudyAir` as the medium.
pub mod linked_clouds {
    include!(concat!(env!("OUT_DIR"), "/linked_clouds/orr_kernels.rs"));
}

/// [`linked`]'s kernels and orr_terrain's, with its grass on the examples' meadow (`grass/`) linked
/// too.
pub mod linked_grass {
    include!(concat!(env!("OUT_DIR"), "/linked_grass/orr_kernels.rs"));
}

/// [`linked`]'s kernels and orr_terrain's, with its ground and grass over the terrain example's
/// land (`terrain/`) linked too.
pub mod linked_terrain {
    include!(concat!(env!("OUT_DIR"), "/linked_terrain/orr_kernels.rs"));
}

/// [`linked`]'s kernels and orr_terrain's, with its ground and its ocean over the ocean example's
/// land (`ocean/`) linked too.
pub mod linked_ocean {
    include!(concat!(env!("OUT_DIR"), "/linked_ocean/orr_kernels.rs"));
}

/// [`linked_terrain`]'s over the nvidia-forest example's land (`nvidia-forest/land/`).
pub mod linked_forest {
    include!(concat!(env!("OUT_DIR"), "/linked_forest/orr_kernels.rs"));
}

impl SiteData for Meadow {
    const TYPE: &'static str = "MeadowSite";
}

impl SiteData for Mountains {
    const TYPE: &'static str = "MountainSite";
}

impl LandData for Mountains {
    const TYPE: &'static str = "MountainLand";
}

/// The record the ocean example's land reads, an `int4`.
pub struct Islet;

impl LandData for Islet {
    const TYPE: &'static str = "IsletLand";
}

impl SiteData for ForestLand {
    const TYPE: &'static str = "PackSite";
}

impl LandData for ForestLand {
    const TYPE: &'static str = "PackLand";
}

/// The examples' NGX project id.
#[cfg(all(feature = "dlss", not(target_vendor = "apple")))]
pub const PROJECT_ID: Uuid = Uuid::from_u128(0x5d1e_7a40_c2b9_4f86_9e3d_61a0_b8f2_47c5);

/// Asks [`device`] for counter sessions (`DeviceDesc::perf_counters`), loading the Nsight Perf
/// SDK's host library from the SDK `NVPERF_SDK_PATH` names when it is set, else by the system's
/// library search; call before its first use.
#[cfg(feature = "nsight-perf")]
pub fn request_perf_counters() {
    PERF_COUNTERS.store(true, Ordering::Relaxed);
}

#[cfg(feature = "nsight-perf")]
static PERF_COUNTERS: AtomicBool = AtomicBool::new(false);

/// The store the tests share for `var` and `name` ([`test_util::dirs::store`]), so examples and
/// tests find each other's kernel code and, on Metal, pipelines. Trims it.
fn shared_store(
    var: &str,
    name: &str,
    trim: fn(&Path, Duration, u64) -> Result<(), String>,
) -> PathBuf {
    let dir = test_util::dirs::store(var, name);
    if let Err(e) = trim(
        &dir,
        test_util::dirs::STORE_AGE,
        test_util::dirs::STORE_BYTES,
    ) {
        log::warn!("{} not trimmed: {e}", dir.display());
    }
    dir
}

/// The folder of the examples' USD stages.
pub fn usd_dir() -> PathBuf {
    // Bazel's CARGO_MANIFEST_DIR is relative.
    let root = test_util::dirs::workspace().unwrap_or_default();
    root.join(env!("CARGO_MANIFEST_DIR")).join("usd")
}

/// Runs an example and ends the process, while a worker may still be in a job that nobody waits for
/// ([`Workers`]). One that panicked ends it with 101, as Rust does.
pub fn run(example: impl FnOnce()) {
    run_for_status(|| {
        example();
        0
    })
}

/// [`run`] for a program that returns the status to end with.
pub fn run_for_status(program: impl FnOnce() -> i32) -> ! {
    let status = std::panic::catch_unwind(AssertUnwindSafe(program)).unwrap_or(101);
    // A reader that closed the pipe has all it wanted.
    let _ = io::stdout().flush();
    exit(status)
}

/// Ends the process with `status` at once, without what is left to print. A return from `main` would take the driver and the Slang
/// compiler apart under workers that still compile, which nothing can interrupt, and crash.
pub fn exit(status: i32) -> ! {
    #[cfg(unix)]
    // SAFETY: `_exit` takes any status and does not return.
    unsafe {
        libc::_exit(status)
    }
    // Windows ends the other threads before it unloads a library.
    #[cfg(not(unix))]
    std::process::exit(status)
}

/// Logs info and above to stderr, with `RUST_LOG` adding to or overriding that. [`device`]
/// starts it; examples that log before creating the device start it first.
pub fn init_logging() {
    let _ = env_logger::Builder::new()
        .parse_filters("info")
        .parse_default_env()
        .is_test(true)
        .try_init();
}

/// The process's device, created on first use with every queue, NGX's extensions where NGX offers
/// them, ANR's where `ORR_DENOISER` asks for ANR, and the validation and diagnostics the environment asks for
/// ([`DeviceDesc::from_env`]). Starts [`init_logging`].
pub fn device() -> &'static Device {
    try_device().expect("device")
}

/// [`device`], or why there is none.
pub fn try_device() -> Result<&'static Device, &'static orr::gpu::Error> {
    static DEVICE: OnceLock<Result<Device, orr::gpu::Error>> = OnceLock::new();
    let made = DEVICE.get_or_init(|| {
        init_logging();
        #[cfg(all(feature = "anr", not(target_vendor = "apple")))]
        let anr = AnrSdk::device_hooks();
        let asked: &[Option<&dyn DeviceHooks>] = &[
            #[cfg(all(feature = "dlss", not(target_vendor = "apple")))]
            Some(&DlssSdk::device_hooks(PROJECT_ID)),
            #[cfg(all(feature = "anr", not(target_vendor = "apple")))]
            (denoiser::asked() == Denoiser::Anr).then_some(&anr),
        ];
        let hooks: Vec<_> = asked.iter().copied().flatten().collect();
        let kernels = shared_store("ORR_KERNEL_STORE", "kernels", |dir, age, bytes| {
            orr::gpu::trim_kernel_store(dir, age, bytes).map_err(|e| e.to_string())
        });
        orr::gpu::set_kernel_store(&kernels);
        let store = shared_store(
            "ORR_TEST_PIPELINE_STORE",
            "test-pipelines",
            |dir, age, bytes| {
                orr::gpu::trim_pipeline_store(dir, age, bytes).map_err(|e| e.to_string())
            },
        );
        // For the screenshot tests, whose compiles `xtask compiles` lists.
        let records = test_util::dirs::compile_records();
        #[cfg(feature = "nsight-perf")]
        let perf_sdk = std::env::var_os("NVPERF_SDK_PATH").map(PathBuf::from);
        let desc = DeviceDesc {
            name: "orr-examples",
            pipeline_store: Some(&store),
            compile_records: records.as_deref(),
            hooks: &hooks,
            queues: QueueRequest {
                render_compute: true,
                async_compute: true,
                copy: true,
                present: true,
            },
            #[cfg(feature = "nsight-perf")]
            perf_counters: PERF_COUNTERS
                .load(Ordering::Relaxed)
                .then_some(orr::gpu::CounterDesc {
                    sdk: perf_sdk.as_deref(),
                }),
            ..DeviceDesc::from_env()?
        };
        Device::new(&desc)
    });
    made.as_ref()
}

/// The platform's ray reconstruction, upscaling and frame generation: DLSS, or MetalFX on Apple.
#[cfg(all(feature = "dlss", not(target_vendor = "apple")))]
pub type PlatformBackend = DlssSdk;
/// The platform's ray reconstruction, upscaling and frame generation: DLSS, or MetalFX on Apple.
#[cfg(all(feature = "metalfx", target_vendor = "apple"))]
pub type PlatformBackend = orr::output::MetalFx;

/// The platform's backend on the examples' device, or `None` with a warning saying why not.
#[cfg(any(
    all(feature = "dlss", not(target_vendor = "apple")),
    all(feature = "metalfx", target_vendor = "apple")
))]
pub fn platform_backend() -> Option<PlatformBackend> {
    cfg_select! {
        not(target_vendor = "apple") => DlssSdk::new(device(), PROJECT_ID)
            .inspect_err(|e| log::warn!("no DLSS: {e}"))
            .ok(),
        _ => Some(orr::output::MetalFx::new(device())),
    }
}

/// Ray reconstruction: the platform's, starting on a thread of its own as NGX takes a while to, or
/// one made at the end: Open Image Denoise's where the device has none, or what `ORR_DENOISER` asks
/// for.
pub struct StartingReconstruction {
    #[cfg(any(
        all(feature = "dlss", not(target_vendor = "apple")),
        all(feature = "metalfx", target_vendor = "apple"),
    ))]
    platform: JoinHandle<Option<PlatformBackend>>,
}

impl StartingReconstruction {
    /// Creates the device first where it isn't yet ([`device`]).
    #[expect(clippy::new_without_default, reason = "it starts a thread")]
    pub fn new() -> Self {
        device();
        Self {
            #[cfg(any(
                all(feature = "dlss", not(target_vendor = "apple")),
                all(feature = "metalfx", target_vendor = "apple"),
            ))]
            platform: std::thread::spawn(|| {
                let another = match denoiser::asked() {
                    Denoiser::Platform => false,
                    Denoiser::Oidn => cfg!(all(feature = "oidn", not(target_vendor = "apple"))),
                    Denoiser::Anr => true,
                };
                (!another).then(platform_backend).flatten()
            }),
        }
    }

    /// Waits for it and gives it to `renderer`. Returns whether the device runs any.
    pub fn enable(self, renderer: &mut Renderer) -> bool {
        #[cfg(any(
            all(feature = "dlss", not(target_vendor = "apple")),
            all(feature = "metalfx", target_vendor = "apple"),
        ))]
        {
            let platform = self.platform.join().expect("ray reconstruction");
            if platform.is_some_and(|b| renderer.set_reconstruction(b)) {
                return true;
            }
        }
        if denoiser::asked() == Denoiser::Anr {
            cfg_select! {
                all(feature = "anr", not(target_vendor = "apple")) => {
                    return renderer.set_reconstruction(anr().clone());
                }
                _ => panic!("ORR_DENOISER anr: orr is built without ANR"),
            }
        }
        #[cfg(all(feature = "oidn", not(target_vendor = "apple")))]
        if let Some(weights) = oidn_weights() {
            let oidn = orr::output::Oidn::new(device(), &weights).expect("Open Image Denoise");
            return renderer.set_reconstruction(oidn);
        }
        let _ = renderer;
        log::warn!("this device runs no ray reconstruction");
        false
    }
}

/// Gives `renderer` ray reconstruction ([`StartingReconstruction`]). Returns whether it does.
pub fn enable_reconstruction(renderer: &mut Renderer) -> bool {
    StartingReconstruction::new().enable(renderer)
}

/// ANR on the examples' device.
#[cfg(all(feature = "anr", not(target_vendor = "apple")))]
fn anr() -> &'static orr::output::Anr {
    static ANR: OnceLock<orr::output::Anr> = OnceLock::new();
    ANR.get_or_init(|| orr::output::Anr::new(device()).expect("ANR"))
}

/// Frame generation on a window's display, the platform's or ANR's where `ORR_DENOISER` asks for
/// it, one generated image between rendered frames: `--frame-generation` turns it on from the start, the `F` key switches it while it runs.
/// It keeps to one image because the recommended Dynamic mode generates none while a frame takes the
/// GPU longer than its base interval.
#[derive(Default)]
pub struct FrameGenerationSwitch {
    #[cfg(any(
        all(feature = "dlss", not(target_vendor = "apple")),
        all(feature = "metalfx", target_vendor = "apple")
    ))]
    backend: Option<PlatformBackend>,
}

impl FrameGenerationSwitch {
    pub fn new(display: Option<&mut Display>, options: &Options) -> Self {
        let mut switch = Self::default();
        if let Some(display) = display
            && options.has("--frame-generation")
        {
            switch.set(display, FrameGenerationMode::Fixed(1));
        }
        switch
    }

    /// Switches frame generation if `key` is `F`.
    pub fn press(&mut self, display: &mut Display, key: window::KeyCode) {
        if key == window::KeyCode::KeyF {
            let mode = match display.frame_generation_mode() {
                FrameGenerationMode::Off => FrameGenerationMode::Fixed(1),
                _ => FrameGenerationMode::Off,
            };
            self.set(display, mode);
        }
    }

    fn set(&mut self, display: &mut Display, mode: FrameGenerationMode) {
        #[cfg(all(feature = "anr", not(target_vendor = "apple")))]
        if denoiser::asked() == Denoiser::Anr {
            log_frame_generation(mode, display.set_frame_generation(anr().clone(), mode));
            return;
        }
        cfg_select! {
            any(
                all(feature = "dlss", not(target_vendor = "apple")),
                all(feature = "metalfx", target_vendor = "apple"),
            ) => {
                if self.backend.is_none() {
                    self.backend = platform_backend();
                }
                let Some(backend) = &self.backend else {
                    log::warn!("this device generates no frames");
                    return;
                };
                log_frame_generation(mode, display.set_frame_generation(backend.clone(), mode));
            }
            _ => {
                let _ = (display, mode);
                log::warn!("this device generates no frames");
            }
        }
    }
}

#[cfg(any(
    all(any(feature = "anr", feature = "dlss"), not(target_vendor = "apple")),
    all(feature = "metalfx", target_vendor = "apple"),
))]
fn log_frame_generation(mode: FrameGenerationMode, set: orr::output::Result<()>) {
    match set {
        Ok(()) => log::info!("frame generation {mode:?}"),
        Err(e) => log::warn!("frame generation {mode:?}: {e}"),
    }
}

/// Panics if the validation layer has reported anything.
pub fn assert_clean() {
    let messages = device().validation_messages();
    assert_eq!(messages, 0, "validation messages (see the log)");
}

/// The lens effects a run can compare by eye: `--no-glare` and `--no-motion-blur` turn them off
/// from the start, the `G` and `B` keys switch them while it runs.
#[derive(Debug)]
pub struct LensSwitches {
    glare: bool,
    motion_blur: bool,
}

impl LensSwitches {
    pub fn new(options: &Options) -> Self {
        Self {
            glare: !options.has("--no-glare"),
            motion_blur: !options.has("--no-motion-blur"),
        }
    }

    /// Switches the effect `key` belongs to, if any, and logs it.
    pub fn press(&mut self, key: window::KeyCode) {
        match key {
            window::KeyCode::KeyG => self.glare = !self.glare,
            window::KeyCode::KeyB => self.motion_blur = !self.motion_blur,
            _ => return,
        }
        log::info!("{self}");
    }

    /// The default lens with the switched-off effects removed.
    pub fn lens(&self) -> Lens {
        let mut lens = Lens::default();
        if !self.glare {
            lens.glare = None;
        }
        if !self.motion_blur {
            lens.shutter = 0.0;
        }
        lens
    }
}

impl std::fmt::Display for LensSwitches {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let on = |b| if b { "on" } else { "off" };
        write!(
            f,
            "glare {}, motion blur {}",
            on(self.glare),
            on(self.motion_blur)
        )
    }
}

pub use test_util::dirs::git_rev;

/// Where examples write their reports, made if needed.
pub fn report_dir() -> PathBuf {
    let dir = test_util::dirs::outputs("orr-reports");
    std::fs::create_dir_all(&dir).expect("report directory");
    dir
}

/// How an example runs.
#[derive(Clone, Debug)]
pub struct Options {
    /// Frames to render; `None` runs until the window closes, or its film is written.
    pub frames: Option<u64>,
    /// No window: render offscreen and capture the last frame.
    pub headless: bool,
    /// Where `main` writes the headless capture.
    pub out: Option<PathBuf>,
    /// The window writes this film instead of opening.
    pub record: Option<Record>,
    /// Arguments the example reads itself.
    pub rest: Vec<String>,
}

impl Options {
    /// Reads `[--headless] [--frames N] [--out file.png] [other...]` from the command line, for an
    /// example that records no films.
    pub fn from_args() -> Self {
        let options = Self::from_args_or_record();
        assert!(options.record.is_none(), "this example has no --record");
        options
    }

    /// [`Options::from_args`] with `[--record FILE]`, for an example whose window is
    /// [`Window::for_run`](window::Window::for_run)'s.
    pub fn from_args_or_record() -> Self {
        let mut o = Options {
            frames: None,
            headless: false,
            out: None,
            record: None,
            rest: Vec::new(),
        };
        let mut record = None;
        let mut args = std::env::args().skip(1);
        while let Some(a) = args.next() {
            match a.as_str() {
                "--headless" => o.headless = true,
                "--frames" => {
                    o.frames = Some(
                        args.next()
                            .and_then(|n| n.parse().ok())
                            .expect("--frames takes a count"),
                    );
                }
                "--out" => o.out = Some(args.next().expect("--out takes a path").into()),
                "--record" => {
                    record = Some(args.next().expect("--record takes a path").into());
                }
                _ => o.rest.push(a),
            }
        }
        if let Some(file) = record {
            o.record = Some(Record::new(&o, file));
            // They are the film's.
            o.frames = None;
        } else {
            assert!(!o.has("--path"), "--path is a film's, for --record");
        }
        o
    }

    /// A headless run of `frames` frames with `rest` as the example's own arguments.
    pub fn headless(frames: u64, rest: &[&str]) -> Self {
        Options {
            frames: Some(frames),
            headless: true,
            out: None,
            record: None,
            rest: rest.iter().map(|s| (*s).to_owned()).collect(),
        }
    }

    /// Waits for the path tracing kernels when the run counts or captures frames, so each is lit.
    /// A window left to run stays live while they compile.
    pub fn wait_for_paths(&self, renderer: &mut Renderer) {
        let counts = self.frames.is_some() || self.record.is_some();
        if self.headless || counts || self.out.is_some() {
            renderer.wait_paths().expect("path kernels");
        }
    }

    /// Seconds from the first frame of a run that `started` then to its frame `i`. Headless runs and
    /// films step by a fixed amount, so they repeat exactly.
    pub fn clock(&self, i: u64, started: Instant) -> f64 {
        if self.headless || self.record.is_some() {
            // At a film's rate, or at 60 Hz.
            i as f64 / f64::from(self.record.as_ref().map_or(60, Record::rate))
        } else {
            started.elapsed().as_secs_f64()
        }
    }

    /// Whether `flag` is one of the example's own arguments.
    pub fn has(&self, flag: &str) -> bool {
        self.rest.iter().any(|a| a == flag)
    }

    /// The argument after `flag` among the example's own arguments.
    pub fn value(&self, flag: &str) -> Option<&str> {
        let at = self.rest.iter().position(|a| a == flag)?;
        let value = self.rest.get(at + 1);
        Some(value.unwrap_or_else(|| panic!("{flag} takes a value")))
    }

    /// `--extent`'s value, or `default`.
    pub fn extent(&self, default: [u32; 2]) -> [u32; 2] {
        (self.value("--extent")).map_or(default, |v| {
            parse_extent(v).unwrap_or_else(|e| panic!("{e}"))
        })
    }

    /// `--reconstruction`'s value. Without it a window or a film upscales at the size that suits its
    /// extent and a headless run has none.
    pub fn reconstruction(&self) -> Reconstruction {
        match self.value("--reconstruction") {
            Some(mode) => parse_reconstruction(mode).unwrap_or_else(|e| panic!("{e}")),
            None if self.headless => Reconstruction::Off,
            None => Reconstruction::default(),
        }
    }

    /// Has `write` write the image to `out`, or to `<name>.png` beside the executable.
    pub fn save(&self, name: &str, write: impl FnOnce(&Path) -> io::Result<()>) {
        save(&self.out_path(name), write);
    }

    /// `--out`, or `name` beside the executable.
    pub fn out_path(&self, name: &str) -> PathBuf {
        self.out.clone().unwrap_or_else(|| {
            std::env::current_exe()
                .expect("executable path")
                .with_file_name(name)
        })
    }
}

/// `--reconstruction`'s value.
pub fn parse_reconstruction(mode: &str) -> Result<Reconstruction, String> {
    let fixed = |mode| Reconstruction::Upscale(UpscaleQuality::Fixed(mode));
    Ok(match mode {
        "off" => Reconstruction::Off,
        "native" => Reconstruction::Dlaa,
        "upscale" => Reconstruction::default(),
        "quality" => fixed(UpscaleMode::Quality),
        "balanced" => fixed(UpscaleMode::Balanced),
        "performance" => fixed(UpscaleMode::Performance),
        "ultra-performance" => fixed(UpscaleMode::UltraPerformance),
        _ => {
            return Err(
                "expected off, native, upscale, quality, balanced, performance or \
                 ultra-performance"
                    .into(),
            );
        }
    })
}

/// The pixels of `WxH`.
pub fn parse_extent(value: &str) -> Result<[u32; 2], String> {
    let sides = value.split_once('x').and_then(|(w, h)| {
        let side = |s: &str| s.parse().ok().filter(|&n: &u32| n > 0);
        Some([side(w)?, side(h)?])
    });
    sides.ok_or_else(|| "it takes a width and a height, such as 1920x1080".into())
}

/// `texels` of Rgba16Float read back from an image `size` pixels large, as a display shows them:
/// linear Rec.709 with 1.0 at paper white.
pub fn linear_image(size: [u32; 2], texels: &Allocation<[u16; 4]>) -> Screenshot {
    let texels = texels.as_slice().expect("readback").as_flattened();
    Screenshot {
        frame: 0,
        size,
        rgba: (texels.iter())
            .map(|&h| half::f16::from_bits(h).to_f32())
            .collect(),
        scene_referred: false,
        primaries: orr_color::Primaries::Rec709,
        paper_white_nits: 250.0,
        hdr: false,
    }
}

/// Packed sRGB RGBA8 words read back from an image `size` pixels large.
pub fn srgb8_image(size: [u32; 2], words: &Allocation<u32>) -> Srgb8Image {
    Srgb8Image {
        size,
        rgba: bytemuck::cast_slice(words.as_slice().expect("readback")).to_vec(),
    }
}

/// Has `write` write an image to `path`, with `.png` added unless it ends in that or `.exr`, and logs
/// that it did.
pub fn save(path: &Path, write: impl FnOnce(&Path) -> io::Result<()>) {
    let mut path = path.to_owned();
    let image = |e: &OsStr| e.eq_ignore_ascii_case("png") || e.eq_ignore_ascii_case("exr");
    if !path.extension().is_some_and(image) {
        path.as_mut_os_string().push(".png");
    }
    write(&path).unwrap_or_else(|e| panic!("writing {}: {e}", path.display()));
    log::info!("wrote {}", path.display());
}

/// Writes `image` to the PNG `path`, and logs that it did.
pub fn save_png(image: &Srgb8Image, path: &Path) {
    save(path, |path| image.save_png(path));
}

/// Linear Rec.709 `c`, the space the examples state their colors in, as the linear Rec.2020 the
/// renderer takes.
pub fn rec2020(c: impl Into<orr::math::Vec3>) -> orr::math::Vec3 {
    orr_color::rec709_to_rec2020(c.into()).as_vec3()
}

/// The red, green and blue of image `path` from 0 to 1 by rows, as stored, and its width. A gray one
/// has its value in all three.
pub fn image_texels(path: &Path) -> (Vec<[f32; 3]>, usize) {
    let image = image::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let texels = image.into_rgb32f();
    let across = texels.width() as usize;
    (texels.pixels().map(|p| p.0).collect(), across)
}

/// The relief of a ground layer whose height and normal maps are the images `height` and `normal`, one
/// repeat of which is `size` m wide.
pub fn measure_relief(height: &Path, normal: &Path, size: f32) -> Relief {
    let (heights, across) = image_texels(height);
    let heights: Vec<f32> = heights.iter().map(|t| t[0]).collect();
    let (normals, wide) = image_texels(normal);
    assert_eq!(wide, across, "{}", normal.display());
    let normals: Vec<[f32; 2]> = (normals.iter())
        .map(|t| [t[0], t[1]].map(|v| 2.0 * v - 1.0))
        .collect();
    let deep = Relief::scale(&heights, &normals, across, size);
    let relief = Relief::measure(&heights, across, size, deep);
    log::info!("{}: {deep:.3} m deep, {relief:?}", height.display());
    relief
}

/// Writes an 8-bit grayscale PNG of `f` over an `n` x `n` grid of unit coordinates to
/// `path`, for the cook to read.
pub fn gray_png(path: &Path, n: u32, f: impl Fn(f32, f32) -> u8) {
    let data: Vec<u8> = (0..n * n)
        .map(|i| f((i % n) as f32 / n as f32, (i / n) as f32 / n as f32))
        .collect();
    let file =
        std::fs::File::create(path).unwrap_or_else(|e| panic!("creating {}: {e}", path.display()));
    let mut enc = png::Encoder::new(io::BufWriter::new(file), n, n);
    enc.set_color(png::ColorType::Grayscale);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()
        .and_then(|mut w| w.write_image_data(&data))
        .unwrap_or_else(|e| panic!("writing {}: {e}", path.display()));
}

/// Frame `n` of a fixed 60 Hz clock, so headless runs repeat exactly.
pub fn fixed_time(n: u64) -> FrameTime {
    FrameTime {
        absolute: n as f64 / 60.0,
        delta: 1.0 / 60.0,
    }
}

/// Mounts `source` and renders empty frames until it is mounted and the frame id reaches
/// `first_frame`, so the frames after it, whose light sampling follows the frame id, repeat
/// across runs. Returns the mount and the last frame id. Panics if the mount fails or takes
/// longer than ten minutes.
pub fn mount_at(renderer: &mut Renderer, source: PackSource, first_frame: u64) -> (MountId, u64) {
    let (mounts, frame) = mount_all_at(renderer, vec![source], first_frame);
    (mounts[0], frame)
}

/// [`mount_at`] for several sources at once.
pub fn mount_all_at(
    renderer: &mut Renderer,
    sources: Vec<PackSource>,
    first_frame: u64,
) -> (Vec<MountId>, u64) {
    let start = Instant::now();
    // On a first run, the pipelines' compiles go ahead of the mount.
    let waiting = || match start.elapsed() > Duration::from_mins(10) {
        true => Err("mounting takes too long".to_owned()),
        false => Ok(()),
    };
    try_mount_all_at(renderer, sources, first_frame, waiting).unwrap_or_else(|e| panic!("{e}"))
}

/// [`mount_all_at`], or why the mounts aren't there. Calls `waiting` after each frame, whose error
/// ends the wait.
pub fn try_mount_all_at(
    renderer: &mut Renderer,
    sources: Vec<PackSource>,
    first_frame: u64,
    mut waiting: impl FnMut() -> Result<(), String>,
) -> Result<(Vec<MountId>, u64), String> {
    let mounts: Vec<MountId> = sources.into_iter().map(|s| renderer.mount(s)).collect();
    let pending = |r: &Renderer| {
        mounts
            .iter()
            .any(|&m| matches!(r.mount_state(m), LoadState::Pending))
    };
    let mut frame = 0;
    let start = Instant::now();
    while pending(renderer) || frame < first_frame {
        frame += 1;
        let f = renderer
            .begin_frame(FrameDesc {
                time: fixed_time(frame),
                scenes: &[],
                display: None,
            })
            .map_err(|e| e.to_string())?;
        f.end().map_err(|e| e.to_string())?;
        waiting()?;
        if pending(renderer) {
            // Longer the longer it takes, or a mount behind compiles would outlast `first_frame`.
            let (short, long) = (Duration::from_millis(1), Duration::from_secs(1));
            std::thread::sleep(match frame < first_frame {
                true => (start.elapsed() / 5).clamp(short, long),
                false => short,
            });
        }
    }
    if frame > first_frame {
        log::warn!("mounting took {frame} frames; this run will not repeat others exactly");
    }
    for &m in &mounts {
        if let LoadState::Failed(e) = renderer.mount_state(m) {
            return Err(format!("mount failed: {e}"));
        }
    }
    Ok((mounts, frame))
}

/// The wind over an example's scene: a gentle breeze.
pub fn breeze() -> Wind {
    Wind {
        velocity: Vec2::new(4.5, 2.2),
        ..Wind::default()
    }
}

/// The entries of `class` in `archive`.
pub fn entries(archive: &Archive, class: Class) -> impl Iterator<Item = &Entry> {
    archive
        .entries()
        .iter()
        .filter(move |e| e.class == class as u16)
}

/// Blob 0 of entry `id` in `archive`, decoded: the header a CPU reader parses.
pub fn entry_head(archive: &Archive, id: AssetId) -> Option<Vec<u8>> {
    Some(read_blob(archive, archive.find(id)?, 0))
}

/// Blob `i` of `entry` in `archive`, decoded.
pub fn read_blob(archive: &Archive, entry: &Entry, i: usize) -> Vec<u8> {
    try_read_blob(archive, entry, i).unwrap_or_else(|e| panic!("{e}"))
}

/// [`read_blob`], or what is wrong with it.
pub fn try_read_blob(archive: &Archive, entry: &Entry, i: usize) -> Result<Vec<u8>, String> {
    let failed = |e: &dyn std::fmt::Display| format!("{}: {e}", archive.name(entry));
    let b = (archive.blobs(entry).get(i)).ok_or_else(|| failed(&"it lacks a blob"))?;
    let mut bytes = vec![0; b.raw_len as usize];
    archive.read(b, &mut bytes).map_err(|e| failed(&e))?;
    Ok(bytes)
}

/// The options of a cook of downloaded files: the examples share a cache of what they cooked, so a
/// later run cooks nothing again.
pub fn cached_cook() -> CookOptions {
    CookOptions {
        cache: Some(std::env::temp_dir().join("orr-examples-cooked")),
        cache_cap: Some(1 << 30),
        ..CookOptions::default()
    }
}

/// Runs `cook` on a thread of its own, for an example to start its device and renderer beside it.
/// Starts [`init_logging`], which the cook logs through.
pub fn spawn_cook<T: Send + 'static>(cook: impl FnOnce() -> T + Send + 'static) -> JoinHandle<T> {
    init_logging();
    std::thread::Builder::new()
        .name("cook".into())
        .spawn(cook)
        .expect("spawning the cook")
}

/// How long dropping [`Workers`] waits for them, which covers the jobs that take milliseconds.
const WORKER_STOP_WAIT: Duration = Duration::from_millis(100);

/// Threads lent to orr's loading side until dropped.
pub struct Workers {
    loading: Arc<Loading>,
    threads: Vec<JoinHandle<()>>,
    /// Disconnects when every thread has ended; nothing is sent on it.
    ended: Receiver<()>,
}

impl Workers {
    /// Two threads for every three hardware threads, and two at least. While jobs keep more of them
    /// busy than that, the threads that render, present and step physics wait for a core and frames
    /// come late.
    pub fn machine(loading: Arc<Loading>) -> Self {
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        Self::new(loading, (threads * 2 / 3).max(2))
    }

    pub fn new(loading: Arc<Loading>, count: usize) -> Self {
        let (running, ended) = mpsc::channel();
        let threads = Vec::from_fn(count, |i| {
            let l = Arc::clone(&loading);
            let running = running.clone();
            std::thread::Builder::new()
                .name(format!("loading worker {i}"))
                .spawn(move || {
                    // The profiler reads no OS thread name on macOS, and Linux cuts one at
                    // 15 bytes.
                    orr::gpu::name_thread!(&format!("loading worker {i}"));
                    l.run_worker();
                    drop(running);
                })
                .expect("spawning a loading worker")
        });
        Workers {
            loading,
            threads,
            ended,
        }
    }
}

impl Drop for Workers {
    /// Stops the workers. One still in a job after `WORKER_STOP_WAIT` finishes it on its own or
    /// dies with the process ([`run`]): a pipeline compile cannot be interrupted, and closing a window
    /// should not wait minutes for one the process no longer needs.
    fn drop(&mut self) {
        self.loading.stop_workers();
        let all_ended = matches!(
            self.ended.recv_timeout(WORKER_STOP_WAIT),
            Err(RecvTimeoutError::Disconnected)
        );
        for t in self
            .threads
            .drain(..)
            .filter(|t| all_ended || t.is_finished())
        {
            t.join().expect("loading worker");
        }
    }
}
