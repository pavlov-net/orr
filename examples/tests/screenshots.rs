//! Runs each example headless and compares its last frame with its reference in
//! `references/`; `ORR_BLESS=1` rewrites the references. The examples whose own kernels shade
//! a raster image compare by FLIP, as their images repeat exactly. The path-traced ones compare
//! an average of their frames by block means with the converged render of their `--reference`
//! mode, which is what `ORR_BLESS=1` writes for them.
//! hdr-calibration shows what a display does with its patterns and has no headless run. The
//! dlss example's super resolution is compared with the same view rendered at the output size
//! instead.

#[allow(dead_code)]
#[path = "../cluster-rt.rs"]
mod cluster_rt;
#[allow(dead_code)]
#[path = "../dielectrics.rs"]
mod dielectrics;
#[allow(dead_code)]
#[path = "../gpu-basics.rs"]
mod gpu_basics;
#[allow(dead_code)]
#[path = "../producer-field.rs"]
mod producer_field;
#[allow(dead_code)]
#[cfg(reconstruction)]
#[path = "../reconstruction.rs"]
mod reconstruction;
#[allow(dead_code)]
#[path = "../rigid-parts.rs"]
mod rigid_parts;
#[allow(dead_code)]
#[path = "../skinned.rs"]
mod skinned;
#[allow(dead_code)]
#[path = "../sky.rs"]
mod sky;
#[allow(dead_code)]
#[path = "../viewer.rs"]
mod viewer;

use std::path::Path;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use orr::orr_gpu::{ClearColor, ColorAttachment, ColorLoad, Format, Rendering};
use orr::orr_gpu::{QueueKind, Texture, TextureDesc, TextureMemory, TextureUsage, TimelinePoint};
use orr::orr_pack::material::Material;
use orr::orr_pack::{AssetId, Target};
use orr::{
    AccumulatedImage, Accumulator, Exposure, FrameDesc, Glare, GroupWriter, HookPass,
    InstanceFlags, InstancesDesc, Lens, LensDistortion, LightingDebugView, LitView, OutputDebug,
    PackSource, Projection, Reconstruction, ReconstructionMode, ReferenceSettings, Renderer,
    RendererDesc, SceneDesc, SceneId, Screenshot, ScreenshotRequest, TextureFilter, ThinLens,
    TransformGroupDesc, TransformGroupId, TransparencyPass, UpscaleMode, UpscaleQuality,
    ViewHistoryId, ViewHooks, ViewLighting, ViewOutput, ViewTarget,
};
use orr_cook::{ArchiveSpec, AssetSpec, LodMode, Manifest, MeshSettings, Source};
use orr_examples::linked::KERNELS;
use orr_examples::mesh::MeshBuilder;
use orr_examples::scene::{FOV_Y, Showcase, TARGET, orbit_eye};
use orr_examples::{
    Capture, LinearCapture, Options, Workers, assert_clean, device, enable_reconstruction,
    fixed_time, mount_at,
};
use orr_math::camera::rh::view;
use orr_math::{Affine3, DVec3, Quat, Vec3};
use orr_scene::testing::{Image, Pixels, Tolerance, check, flip};

/// Frames a converged reference renders: 16,384 averaged, after the 30 its exposure settles over.
const REFERENCE_FRAMES: u64 = 16_384 + 30;

/// The block means a path-traced example's 90-frame average keeps to against its converged
/// reference, at `relative` of each 32 px block's mean plus 0.005 in linear terms, past the
/// blocks `skip` meets. Each test's `relative` is about twice the widest spread its 90-frame
/// averages show between independent runs of the same code.
const fn converged(relative: f32, skip: &'static [[u32; 4]]) -> Tolerance {
    Tolerance::Blocks {
        size: 32,
        relative,
        floor: 0.005,
        skip,
    }
}

/// Measured spread at most the 0.005 floor: no block of the sky's averages moves further between
/// runs.
const SKY: Tolerance = converged(0.03, &[]);
/// Measured spread 1.2% of a block, on the gold knot's highlights.
const VIEWER: Tolerance = converged(0.03, &[]);
/// Measured spread 10.8% of a block, on the pool wall the water's caustics light. The reference does
/// not converge on the jade in any frame count a test can bless: sunlight reaches its scattering
/// interior there only through exit rays that meet the sun's disc, so its blocks are not compared.
const DIELECTRICS: Tolerance = converged(0.15, &[[400, 60, 480, 140]]);

/// The band of the pool's floor beside the glass sphere's caustics, which the sun reaches through
/// the wavy water by manifold next-event estimation alone, at a bound the photons' dilution on a
/// wide sea and their absence both break: blocks of 32 px from (128, 128) to (288, 160).
const POOL_FLOOR: Tolerance = Tolerance::Blocks {
    size: 32,
    relative: 0.05,
    floor: 0.005,
    skip: &[
        [0, 0, 480, 128],
        [0, 160, 480, 270],
        [0, 128, 128, 160],
        [288, 128, 480, 160],
    ],
};

/// One example runs at a time on the shared device.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn image(c: Capture) -> Image {
    Image {
        width: c.width,
        height: c.height,
        pixels: Pixels::Rgba8(c.rgba8),
    }
}

/// `native` and `upscaled` as 8-bit sRGB images that quantize their difference rather than each
/// image: native's codes round as a capture's do, and upscaled's are native's plus 255 times the
/// difference of their encodings, rounded. Two values under half a code apart then give the same
/// code wherever they sit between codes, and wider differences survive.
fn quantized_difference(native: &LinearCapture, upscaled: &LinearCapture) -> (Image, Image) {
    assert_eq!(
        (native.width, native.height),
        (upscaled.width, upscaled.height)
    );
    // Clamped as `srgb8_encode` clamps, NaN to 0.
    let encode = |c: f32| orr_color::srgb_encode(f64::from(if c > 0.0 { c.min(1.0) } else { 0.0 }));
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for (n, u) in native.rgba.iter().zip(&upscaled.rgba) {
        for c in 0..3 {
            let code = orr_color::srgb8_encode(n[c]);
            let step = (255.0 * (encode(u[c]) - encode(n[c]))).round();
            a.push(code);
            b.push((f64::from(code) + step) as u8);
        }
        a.push(255);
        b.push(255);
    }
    let image = |pixels| Image {
        width: native.width,
        height: native.height,
        pixels: Pixels::Rgba8(pixels),
    };
    (image(a), image(b))
}

fn compare(name: &str, c: Capture) {
    let image = image(c);
    let reference = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("references")
        .join(name);
    check(
        &reference,
        &image,
        Tolerance::Flip {
            mean: 0.01,
            p99: 0.1,
        },
    );
}

fn headless(rest: &[&str]) -> Options {
    Options::headless(120, rest)
}

fn blessing() -> bool {
    std::env::var_os("ORR_BLESS").is_some_and(|v| v == "1")
}

/// Compares the capture `test` renders with the converged reference `name` under `tolerance`,
/// or with `ORR_BLESS=1` writes the one `converged` renders in its place, which takes minutes:
/// bless one test at a time. A test that passes no `converged` leaves blessing to the one that
/// renders the same reference.
fn compare_converged(
    name: &str,
    tolerance: Tolerance,
    test: impl FnOnce() -> Option<Capture>,
    converged: Option<&dyn Fn() -> Option<Capture>>,
) {
    let capture = match (blessing(), converged) {
        (false, _) => test(),
        (true, Some(converged)) => converged(),
        (true, None) => return,
    };
    let reference = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("references")
        .join(name);
    check(
        &reference,
        &image(capture.expect("headless capture")),
        tolerance,
    );
}

/// The headless run of a converged reference: `--reference` and `rest` over enough frames.
fn reference(rest: &[&str]) -> Options {
    let mut rest = rest.to_vec();
    rest.push("--reference");
    Options::headless(REFERENCE_FRAMES, &rest)
}

#[test]
fn gpu_basics_matches_its_reference() {
    let _serial = serial();
    compare("gpu-basics", gpu_basics::run(&headless(&[])));
    assert_clean();
}

#[test]
fn cluster_rt_matches_its_references() {
    let _serial = serial();
    let cluster_rt = |rest: &[&str]| cluster_rt::run(&headless(rest)).expect("headless capture");
    compare("cluster-rt", cluster_rt(&[]));
    compare("cluster-rt-clusters", cluster_rt(&["--clusters"]));
    assert_clean();
}

#[test]
fn sky_matches_its_converged_reference() {
    let _serial = serial();
    compare_converged(
        "sky",
        SKY,
        || sky::run(&headless(&[])),
        Some(&|| sky::run(&reference(&[]))),
    );
    assert_clean();
}

#[test]
#[ignore = "superseded by scene S12; deleted once it lands"]
fn viewer_matches_its_converged_reference() {
    let _serial = serial();
    compare_converged(
        "viewer",
        VIEWER,
        || viewer::run(&headless(&[])),
        Some(&|| viewer::run(&reference(&[]))),
    );
    assert_clean();
}

#[test]
fn rigid_parts_matches_its_reference() {
    let _serial = serial();
    compare(
        "rigid-parts",
        rigid_parts::run(&headless(&[])).expect("headless capture"),
    );
    assert_clean();
}

#[test]
fn dielectrics_matches_its_converged_reference() {
    let _serial = serial();
    compare_converged(
        "dielectrics",
        DIELECTRICS,
        || dielectrics::run(&headless(&[])),
        Some(&|| dielectrics::run(&reference(&[]))),
    );
    assert_clean();
}

/// The pool's floor takes the sun through the water as its converged reference does without
/// caustic photons, and with the water a sea 81 patches wide, whose photons thin out over it.
#[test]
fn dielectrics_pool_floor_takes_the_sun_without_photons_and_under_a_sea() {
    let _serial = serial();
    for rest in [&["--photons", "0"][..], &["--sea", "40"]] {
        compare_converged(
            "dielectrics",
            POOL_FLOOR,
            || dielectrics::run(&headless(rest)),
            None,
        );
    }
    assert_clean();
}

#[test]
fn producer_field_matches_its_reference() {
    let _serial = serial();
    let field = producer_field::run(&headless(&[])).expect("headless capture");
    compare("producer-field", field);
    assert_clean();
}

#[test]
fn skinned_matches_its_reference() {
    let _serial = serial();
    compare(
        "skinned",
        skinned::run(&headless(&[])).expect("headless capture"),
    );
    assert_clean();
}

/// The reconstruction example's raster debug view upscaled by the platform's temporal upscaling
/// at Quality, on an orbiting camera, matches the view rendered at the output size, and with
/// DLSS NGX's log names the preset it applied.
#[cfg(reconstruction)]
#[test]
fn super_resolution_matches_the_native_render() {
    let _serial = serial();
    let frames = 64;
    let Some(sr) = reconstruction::run_sr(&Options::headless(frames, &["--sr", "--quality"]))
    else {
        log::warn!("skipped: the platform offers no temporal upscaling here");
        return;
    };
    let native =
        reconstruction::run_sr(&Options::headless(frames, &["--sr", "--native"])).expect("native");
    if cfg!(dlss) {
        let preset = sr.preset.expect("NGX's log names the applied SR preset");
        log::info!("SR preset {preset}");
    }
    let (native, sr) = quantized_difference(
        &native.capture.expect("native capture"),
        &sr.capture.expect("SR capture"),
    );
    let error = flip(&native, &sr);
    log::info!("upscaled at Quality: FLIP {error:?} against the native render");
    // DLSS: measured mean 0.0064 and p99 0.140 (preset K); the jitter sign flipped gives
    // 0.0096 and 0.184. MetalFX (Apple M5) gives 0.0090 and 0.149 with each image rounded to
    // 8 bits on its own; its mean bound comes from that comparison.
    let mean_bound = if cfg!(metalfx) { 0.010 } else { 0.008 };
    assert!(
        error.mean <= mean_bound && error.p99 <= 0.16,
        "SR against native: {error:?}"
    );
    assert_clean();
}

/// A texture a view of `extent` can target.
fn view_target(extent: [u32; 2]) -> Texture {
    device()
        .create_texture(
            &TextureDesc::d2(
                Format::Rgba8Unorm,
                extent[0],
                extent[1],
                TextureUsage::STORAGE | TextureUsage::SAMPLED,
            ),
            TextureMemory::Dedicated,
            "view target",
        )
        .expect("target")
}

/// Waits for `last`, the id and end point of a run's last frame, and returns its screenshot.
fn last_screenshot(
    renderer: &mut Renderer,
    history: ViewHistoryId,
    last: Option<(u64, TimelinePoint)>,
) -> Screenshot {
    let (id, point) = last.expect("a frame");
    device()
        .queue(QueueKind::Render)
        .expect("render queue")
        .wait(point, Duration::from_secs(30))
        .expect("wait");
    renderer.screenshots(history, id).pop().expect("screenshot")
}

/// Radians per frame of an orbiting camera.
const ORBIT_STEP: f64 = 0.01;

/// What one run of the showcase's still camera rendered.
struct StillRun {
    capture: Capture,
    render_extent: [u32; 2],
    mode: Option<ReconstructionMode>,
}

/// How [`StillShowcase::run`] renders.
#[derive(Clone, Copy, Default)]
struct StillSettings {
    reconstruction: Reconstruction,
    /// Averages the frames after the first few in a scene-referred hook.
    average: bool,
    /// Premultiplied pre-exposed color over the whole image at the transparency point.
    overlay: Option<[f32; 4]>,
    /// The accumulation reference, with a lens small enough to do no more than jitter each
    /// pixel's first ray.
    reference: bool,
    /// The camera orbits, reaching the still camera's place on the last frame.
    orbit: bool,
    /// A manual exposure in place of auto exposure.
    ev100: Option<f32>,
}

/// The showcase's camera at `eye`.
fn still_view<'a>(
    scene: SceneId,
    history: ViewHistoryId,
    eye: Vec3,
    camera_cut: bool,
    target: ViewTarget<'a>,
) -> LitView<'a> {
    LitView {
        scene,
        history,
        position: eye.as_dvec3(),
        rotation: view::look_at_quat(eye, TARGET, Vec3::Y).inverse(),
        projection: Projection {
            fov_y: FOV_Y,
            near: 0.05,
        },
        lens: Lens::default(),
        camera_cut,
        not_rendering_scene: false,
        screenshot: None,
        texture_filter: TextureFilter::Hardware,
        target,
    }
}

/// The showcase's scene and a still camera, on one renderer: its pipelines take long to compile
/// in a debug build with the validation layer.
struct StillShowcase {
    showcase: Showcase,
    history: ViewHistoryId,
    frame: u64,
    _workers: Workers,
    renderer: Renderer,
}

impl StillShowcase {
    fn new() -> Self {
        let gpu = device();
        let desc = RendererDesc {
            kernels: &KERNELS,
            ..RendererDesc::default()
        };
        let mut renderer = Renderer::new(gpu, desc).expect("renderer");
        let workers = Workers::new(renderer.loading(), 2);
        let showcase = Showcase::load(&mut renderer, gpu);
        let history = renderer.create_view_history().expect("view history");
        renderer.wait_paths().expect("path kernels");
        let frame = showcase.frame;
        Self {
            showcase,
            history,
            frame,
            _workers: workers,
            renderer,
        }
    }

    /// Renders `frames` frames into a texture of `extent` and returns the last.
    fn run(&mut self, extent: [u32; 2], frames: u64, settings: StillSettings) -> StillRun {
        let gpu = device();
        let frames_in_flight = RendererDesc::default().frames_in_flight;
        let mut average = settings.average.then(|| {
            Accumulator::new(gpu, frames_in_flight, 16, AccumulatedImage::Mean)
                .expect("accumulator")
        });
        let target = view_target(extent);
        let listed = [self.showcase.scene];
        let mut last = None;
        let (mut render_extent, mut mode) = ([0; 2], None);
        for i in 0..frames {
            self.frame += 1;
            let orbit = if settings.orbit { frames - 1 - i } else { 0 };
            let eye = orbit_eye(viewer::STILL_ANGLE + orbit as f64 * ORBIT_STEP);
            let mut f = self
                .renderer
                .begin_frame(FrameDesc {
                    time: fixed_time(self.frame),
                    scenes: &listed,
                    display: None,
                })
                .expect("begin frame");
            let id = f.id();
            f.scene(self.showcase.scene)
                .expect("scene writer")
                .set_focus(eye.as_dvec3());
            let output = ViewOutput {
                reconstruction: settings.reconstruction,
                exposure: settings
                    .ev100
                    .map_or_else(Exposure::default, |ev100| Exposure::Manual { ev100 }),
                ..ViewOutput::default()
            };
            let lighting = ViewLighting {
                reference: settings.reference.then(|| ReferenceSettings {
                    lens: Some(ThinLens {
                        aperture_radius: 1e-4,
                        focus_distance: eye.distance(TARGET),
                    }),
                    ..ReferenceSettings::default()
                }),
                ..ViewLighting::default()
            };
            let view = LitView {
                // The runs are compared with a still image.
                lens: Lens {
                    shutter: 0.0,
                    ..Lens::default()
                },
                screenshot: (i + 1 == frames)
                    .then_some(ScreenshotRequest::Display { include_ui: false }),
                ..still_view(
                    self.showcase.scene,
                    self.history,
                    eye,
                    i == 0,
                    ViewTarget::Texture(&target),
                )
            };
            f.prepare_view(&view, &lighting, &output)
                .expect("prepare view");
            f.update_scenes(&mut |c| self.showcase.sky.record(c, &[]).expect("sky passes"))
                .expect("update scenes");
            let mut sum = average
                .as_mut()
                .map(|a| a.hook(id, extent, false).expect("accumulate hook"));
            let mut overlay = |pass: &mut TransparencyPass<'_, '_>, _| {
                pass.cmd.begin_rendering(&Rendering {
                    extent: pass.extent,
                    colors: &[ColorAttachment {
                        texture: pass.overlay,
                        load: ColorLoad::Clear(ClearColor::Float(
                            settings.overlay.expect("overlay"),
                        )),
                        store: true,
                    }],
                    depth: None,
                });
                pass.cmd.end_rendering();
            };
            let mut hooks = ViewHooks {
                scene_referred: sum
                    .as_mut()
                    .map(|s| s as &mut dyn FnMut(&mut HookPass<'_, '_>)),
                transparency: settings.overlay.is_some().then_some(&mut overlay as _),
                ..ViewHooks::default()
            };
            let rendered = f
                .render_view(&view, &lighting, &output, &mut hooks)
                .expect("render view");
            render_extent = rendered.render_extent;
            mode = rendered.reconstruction;
            last = Some((id, f.end().expect("end frame")));
        }
        let shot = last_screenshot(&mut self.renderer, self.history, last);
        StillRun {
            capture: Capture::from_screenshot(&shot),
            render_extent,
            mode,
        }
    }

    /// Adds a sphere simplified as a cluster DAG, whose cut follows the detail asked for; the
    /// showcase's own meshes have one level.
    fn add_dag_sphere(&mut self) {
        const NAME: &str = "dag sphere";
        let mut sphere = MeshBuilder::default();
        sphere.sphere(0, TARGET + Vec3::new(0.0, 1.0, 3.0), 1.0, 96);
        let manifest = Manifest {
            archives: vec![ArchiveSpec::new(
                Target::Memory,
                vec![AssetSpec {
                    name: NAME.into(),
                    source: Source::Mesh {
                        mesh: sphere.finish(),
                        materials: vec![Material::default()],
                        settings: MeshSettings {
                            lod: LodMode::Dag,
                            ..MeshSettings::default()
                        },
                    },
                }],
            )],
        };
        let pack = orr_cook::cook(&manifest, &Default::default())
            .expect("cook")
            .memory
            .remove(0);
        let (mount, frame) = mount_at(&mut self.renderer, PackSource::Memory(pack), self.frame + 1);
        let model = self
            .renderer
            .model(mount, AssetId::from_name(NAME))
            .expect("model");
        self.frame = frame + 1;
        let listed = [self.showcase.scene];
        let f = self
            .renderer
            .begin_frame(FrameDesc {
                time: fixed_time(self.frame),
                scenes: &listed,
                display: None,
            })
            .expect("begin frame");
        let mut w = f.scene(self.showcase.scene).expect("scene writer");
        let group = w
            .create_transform_group(&TransformGroupDesc {
                count: 1,
                writer: GroupWriter::Cpu,
                anchor: DVec3::ZERO,
            })
            .expect("transform group");
        w.transforms(group, 0, 1)
            .expect("transforms")
            .fill(Affine3::IDENTITY.into());
        w.add_instances(&InstancesDesc {
            model,
            copies: 1,
            transforms: group,
            first: 0,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: 1000.0,
            animation_range: 0.0,
            user_tag: 0,
        })
        .expect("instances");
        drop(w);
        f.end().expect("end frame");
    }

    /// The raster candidate clusters the scene's traversal chooses for these views of the still
    /// camera, rendered together with their reconstruction requests, and prepared before the
    /// scene update or not.
    fn detail(&mut self, views: &[([u32; 2], Reconstruction)], prepared: bool) -> u32 {
        const FRAMES: u32 = 8;
        let scene = self.showcase.scene;
        let listed = [scene];
        let histories: Vec<ViewHistoryId> = views
            .iter()
            .map(|_| self.renderer.create_view_history().expect("view history"))
            .collect();
        let eye = orbit_eye(viewer::STILL_ANGLE);
        let lighting = ViewLighting::default();
        let mut last = None;
        for _ in 0..FRAMES {
            self.frame += 1;
            let mut f = self
                .renderer
                .begin_frame(FrameDesc {
                    time: fixed_time(self.frame),
                    scenes: &listed,
                    display: None,
                })
                .expect("begin frame");
            f.scene(scene)
                .expect("scene writer")
                .set_focus(eye.as_dvec3());
            let lit: Vec<(LitView<'_>, ViewOutput)> = views
                .iter()
                .zip(&histories)
                .map(|(&(extent, reconstruction), &history)| {
                    let target = ViewTarget::Radiance { extent };
                    let view = still_view(scene, history, eye, false, target);
                    let output = ViewOutput {
                        reconstruction,
                        ..ViewOutput::default()
                    };
                    (view, output)
                })
                .collect();
            if prepared {
                for (view, output) in &lit {
                    f.prepare_view(view, &lighting, output).expect("prepare");
                }
            }
            f.update_scenes(&mut |c| self.showcase.sky.record(c, &[]).expect("sky passes"))
                .expect("update scenes");
            for (view, output) in &lit {
                f.render_view(view, &lighting, output, &mut ViewHooks::default())
                    .expect("render view");
            }
            last = Some(f.end().expect("end frame"));
        }
        device()
            .queue(QueueKind::Render)
            .expect("render queue")
            .wait(last.expect("a frame"), Duration::from_secs(30))
            .expect("wait");
        let detail = self.renderer.stats().cuts.candidate_clusters;
        for history in histories {
            self.renderer.destroy_view_history(history);
        }
        detail
    }
}

/// A scene chooses its geometry for the render size of its sharpest view: upscaling to any
/// output chooses what a native render at the render size does, with the view prepared before
/// the scene update or not, and a second, smaller view changes nothing.
#[test]
fn scene_detail_follows_the_render_size_of_its_sharpest_view() {
    let _serial = serial();
    let mut still = StillShowcase::new();
    still.add_dag_sphere();
    let off = Reconstruction::Off;
    let (small, large) = ([160, 90], [640, 360]);
    // Loads the pages the larger view's cut takes.
    still.detail(&[(large, off)], false);
    let native = still.detail(&[(large, off)], false);
    let coarse = still.detail(&[(small, off)], false);
    assert!(
        native > coarse,
        "clusters: {native} at {large:?}, {coarse} at {small:?}"
    );
    assert_eq!(still.detail(&[(large, off)], true), native);
    let both = [(small, off), (large, off)];
    assert_eq!(still.detail(&both, true), native);
    assert_eq!(still.detail(&both, false), native);
    if enable_reconstruction(&mut still.renderer) {
        let upscaled = [(
            [960, 540],
            Reconstruction::Upscale(UpscaleQuality::Fixed(UpscaleMode::Quality)),
        )];
        assert_eq!(still.detail(&upscaled, false), native);
        assert_eq!(still.detail(&upscaled, true), native);
    } else {
        log::warn!("no upscaled case: NGX offers no ray reconstruction here");
    }
    assert_clean();
}

/// `render_view` through the platform's ray reconstruction (DLSS, or MetalFX on Apple) on one
/// renderer: each request renders at the
/// size it resolves to, ray reconstruction at half the output size lands close to the converged
/// image on a still and on a moving camera, the scene-referred hook takes its output, and the
/// transparency overlay reaches the image through the backend's composite.
#[test]
fn render_view_runs_ray_reconstruction() {
    let _serial = serial();
    let mut still = StillShowcase::new();
    let hd = [1920, 1080];
    let plain = StillSettings::default();
    let with = |reconstruction| StillSettings {
        reconstruction,
        ..plain
    };

    let without = still.run(hd, 2, plain);
    assert_eq!((without.render_extent, without.mode), (hd, None));

    if !enable_reconstruction(&mut still.renderer) {
        log::warn!("skipped: NGX offers no ray reconstruction here");
        return;
    }

    for (extent, request, render, mode) in [
        (
            hd,
            Reconstruction::default(),
            [1280, 720],
            Some(ReconstructionMode::Upscale(UpscaleMode::Quality)),
        ),
        (
            [1280, 720],
            Reconstruction::default(),
            [853, 480],
            Some(ReconstructionMode::Upscale(UpscaleMode::Quality)),
        ),
        (
            [64, 32],
            Reconstruction::default(),
            [43, 21],
            Some(ReconstructionMode::Upscale(UpscaleMode::Quality)),
        ),
        (hd, Reconstruction::Dlaa, hd, Some(ReconstructionMode::Dlaa)),
        (
            hd,
            Reconstruction::RenderExtent([1100, 619]),
            [1100, 619],
            Some(ReconstructionMode::Upscale(UpscaleMode::Balanced)),
        ),
        // Nearer DLAA's scale than Quality's, but only a DLAA request runs DLAA.
        (
            hd,
            Reconstruction::RenderExtent([1800, 1012]),
            [1800, 1012],
            Some(ReconstructionMode::Upscale(UpscaleMode::Quality)),
        ),
        (hd, Reconstruction::Off, hd, None),
    ] {
        let run = still.run(extent, 2, with(request));
        assert_eq!((run.render_extent, run.mode), (render, mode), "{request:?}");
    }

    let extent = [640, 360];
    // Where auto exposure settles on the converged image. Each run's camera cut would snap it to
    // that run's own meter, and FLIP adds 0.02 for the 0.04 stops that leaves.
    let off = StillSettings {
        ev100: Some(15.62),
        ..with(Reconstruction::Off)
    };
    let truth = still.run(
        extent,
        256,
        StillSettings {
            average: true,
            reference: true,
            ..off
        },
    );
    let truth = image(truth.capture);
    let error = |run: &StillRun| flip(&truth, &image(run.capture.clone()));
    let noisy = error(&still.run(extent, 8, off));
    let half = StillSettings {
        reconstruction: Reconstruction::Upscale(UpscaleQuality::Fixed(UpscaleMode::Performance)),
        ..off
    };
    let denoised = still.run(extent, 48, half);
    assert_eq!(denoised.render_extent, [320, 180]);
    let moving = error(&still.run(
        extent,
        48,
        StillSettings {
            orbit: true,
            ..half
        },
    ));
    let summed = error(&still.run(
        extent,
        48,
        StillSettings {
            average: true,
            ..half
        },
    ));
    let denoised_error = error(&denoised);
    log::info!(
        "against the converged image: noisy {noisy:?}, still {denoised_error:?}, \
         moving {moving:?}, averaged in the hook {summed:?}"
    );
    // DLSS: measured mean 0.0463-0.0466 still and 0.0544-0.0548 moving, and one path per pixel
    // without ray reconstruction 0.138; the bounds sit three run-to-run spreads (0.0004) above
    // the largest. MetalFX (Apple M5), with 8-bit albedo guides: 0.0683 still and 0.0685 moving,
    // against 0.138 for one path per pixel. The rest of the error is the fireflies in the
    // converged image.
    let (still_bound, moving_bound) = if cfg!(metalfx) {
        (0.071, 0.071)
    } else {
        (0.048, 0.056)
    };
    assert!(
        denoised_error.mean < still_bound,
        "noisy {noisy:?}, still {denoised_error:?}"
    );
    assert!(
        moving.mean < moving_bound,
        "noisy {noisy:?}, moving {moving:?}"
    );
    assert!(
        summed.mean < noisy.mean * 0.75,
        "noisy {noisy:?}, averaged {summed:?}"
    );

    let red_share = |c: &Capture| {
        let (mut red, mut all) = (0.0, 0.0);
        for p in c.rgba8.as_chunks::<4>().0 {
            red += f64::from(p[0]);
            all += f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2]);
        }
        red / all
    };
    let veiled = still.run(
        extent,
        16,
        StillSettings {
            overlay: Some([0.5, 0.0, 0.0, 0.5]),
            ..half
        },
    );
    let (before, after) = (red_share(&denoised.capture), red_share(&veiled.capture));
    log::info!("red share {before:.3} without the overlay, {after:.3} with it");
    assert!(
        after > before + 0.1,
        "red share {before:.3}, then {after:.3}"
    );

    drop(still);
    device().collect_garbage();
    assert_clean();
}

/// The EV100 at which the lamp exposes to 0.5.
const LAMP_EV100: f32 = 14.0;
/// How much brighter glare's checks expose the lamp, so it is past glare's knee.
const GLARE_STOPS: f32 = 4.0;
/// m along the view axis from the camera to the center of the lamp, a 1 m cube: its near face
/// spans 8 of 240 pixels at [`LAMP_FOV_Y`], `0.5 + 0.5 * 120 / (4 * tan(0.5))`, with its edges
/// on pixel edges, where no sample of the view's jitter falls on an edge.
const LAMP_DISTANCE: f64 = 27.957_315_825_686_78;
const LAMP_FOV_Y: f32 = 1.0;

/// What one run of [`Lamp::run`] does.
#[derive(Clone, Copy)]
struct LampSettings {
    /// m per frame along x; the lamp reaches x = 0 on the last frame.
    lamp: f64,
    /// m per frame along x; the camera reaches x = 0 on the last frame.
    camera: f64,
    shutter: f32,
    /// The last frame is a camera cut.
    cut: bool,
    /// The frame before the last resets the scene's lighting and does not render the view.
    scene_reset: bool,
    /// Renders the accumulation reference.
    reference: bool,
    /// Sets hooks that draw nothing.
    hooks: bool,
    reconstruction: Reconstruction,
    glare: bool,
    distortion: bool,
    /// Stops brighter than [`LAMP_EV100`] exposes it; glare only spreads what is past white.
    stops: f32,
    debug_view: LightingDebugView,
}

impl LampSettings {
    fn closed(self) -> Self {
        Self {
            shutter: 0.0,
            ..self
        }
    }

    /// Pixels the blur should reach to each side of a point of the lamp's near face in an
    /// image `height` tall.
    fn half_length(self, height: u32) -> f64 {
        let focal = 0.5 * f64::from(height) / (0.5 * f64::from(LAMP_FOV_Y)).tan();
        let speed = (self.lamp - self.camera).abs();
        0.5 * f64::from(self.shutter) * speed * focal / (LAMP_DISTANCE - 0.5)
    }
}

/// Where the light of an image lies, in pixels.
#[derive(Debug)]
struct Spread {
    energy: f64,
    center: [f64; 2],
    variance: [f64; 2],
}

impl Spread {
    /// Of the green channel of a linear RGBA image `width` wide.
    fn of(rgba: &[f32], width: u32) -> Self {
        let lit = || {
            rgba.as_chunks::<4>().0.iter().enumerate().map(|(i, p)| {
                let at = [i % width as usize, i / width as usize].map(|n| n as f64 + 0.5);
                (at, f64::from(p[1]))
            })
        };
        let energy: f64 = lit().map(|(_, v)| v).sum();
        let center = [0, 1].map(|k| lit().map(|(at, v)| at[k] * v).sum::<f64>() / energy);
        let variance = [0, 1].map(|k| {
            let moment: f64 = lit().map(|(at, v)| (at[k] - center[k]).powi(2) * v).sum();
            moment / energy
        });
        Self {
            energy,
            center,
            variance,
        }
    }

    /// The half width of the box that, convolved along x with the light of `sharp`, gives this
    /// image's variance: a box of width w adds w^2 / 12.
    fn half_length(&self, sharp: &Spread) -> f64 {
        (3.0 * (self.variance[0] - sharp.variance[0]))
            .max(0.0)
            .sqrt()
    }
}

/// A lamp on black in front of a camera, on one renderer.
struct Lamp {
    scene: SceneId,
    group: TransformGroupId,
    history: ViewHistoryId,
    frame: u64,
    /// The extent the last run rendered at.
    render_extent: [u32; 2],
    _workers: Workers,
    renderer: Renderer,
}

impl Lamp {
    fn new() -> Self {
        Self::with_material(Material {
            base_color: [0.0; 3],
            emission_color: [1.0; 3],
            emission_luminance: 0.5 / orr::orr_output::exposure_from_ev100(LAMP_EV100),
            ..Material::default()
        })
    }

    fn with_material(material: Material) -> Self {
        let gpu = device();
        let desc = RendererDesc::default();
        let mut renderer = Renderer::new(gpu, desc).expect("renderer");
        let workers = Workers::new(renderer.loading(), 1);
        let mut mesh = MeshBuilder::default();
        mesh.cuboid(0, Vec3::splat(-0.5), Vec3::splat(0.5), 1);
        let manifest = Manifest {
            archives: vec![ArchiveSpec::new(
                Target::Memory,
                vec![AssetSpec {
                    name: "lamp".into(),
                    source: Source::Mesh {
                        mesh: mesh.finish(),
                        materials: vec![material],
                        settings: MeshSettings::default(),
                    },
                }],
            )],
        };
        let pack = orr_cook::cook(&manifest, &Default::default())
            .expect("cook")
            .memory
            .remove(0);
        let (mount, mut frame) = mount_at(&mut renderer, PackSource::Memory(pack), 1);
        let model = renderer
            .model(mount, AssetId::from_name("lamp"))
            .expect("lamp");
        let scene = renderer
            .create_scene(&SceneDesc::default(), &Default::default())
            .expect("scene");
        let history = renderer.create_view_history().expect("view history");
        renderer.wait_paths().expect("path kernels");
        frame += 1;
        let listed = [scene];
        let f = renderer
            .begin_frame(FrameDesc {
                time: fixed_time(frame),
                scenes: &listed,
                display: None,
            })
            .expect("begin frame");
        let mut w = f.scene(scene).expect("scene writer");
        let group = w
            .create_transform_group(&TransformGroupDesc {
                count: 1,
                writer: GroupWriter::Cpu,
                anchor: DVec3::ZERO,
            })
            .expect("transform group");
        w.transforms(group, 0, 1)
            .expect("transforms")
            .fill(Affine3::IDENTITY.into());
        w.add_instances(&InstancesDesc {
            model,
            copies: 1,
            transforms: group,
            first: 0,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: 1000.0,
            animation_range: 0.0,
            user_tag: 0,
        })
        .expect("instances");
        w.set_focus(DVec3::ZERO);
        drop(w);
        f.end().expect("end frame");
        Self {
            scene,
            group,
            history,
            frame,
            render_extent: [0; 2],
            _workers: workers,
            renderer,
        }
    }

    /// Renders `frames` frames into a texture of `extent`, with a cut on the first, and returns
    /// the last frame's linear RGBA.
    fn run(&mut self, extent: [u32; 2], frames: u32, settings: LampSettings) -> Vec<f32> {
        let target = view_target(extent);
        let listed = [self.scene];
        let mut last = None;
        for i in 0..frames {
            self.frame += 1;
            let behind = f64::from(frames - 1 - i);
            let final_frame = i + 1 == frames;
            let mut f = self
                .renderer
                .begin_frame(FrameDesc {
                    time: fixed_time(self.frame),
                    scenes: &listed,
                    display: None,
                })
                .expect("begin frame");
            let id = f.id();
            let x = -settings.lamp * behind;
            let skipped = settings.scene_reset && i + 2 == frames;
            f.scene(self.scene)
                .expect("scene writer")
                .transforms(self.group, 0, 1)
                .expect("transforms")
                .fill(Affine3::from_translation(Vec3::new(x as f32, 0.0, 0.0)).into());
            if skipped {
                f.scene(self.scene)
                    .expect("scene writer")
                    .reset_lighting_history();
            }
            f.update_scenes(&mut |_| {}).expect("update scenes");
            if skipped {
                f.end().expect("end frame");
                continue;
            }
            let mut scene_referred = |_: &mut HookPass<'_, '_>| {};
            let mut display_linear = |_: &mut HookPass<'_, '_>| {};
            let mut hooks = ViewHooks::default();
            if settings.hooks {
                hooks.scene_referred = Some(&mut scene_referred);
                hooks.display_linear = Some(&mut display_linear);
            }
            let rendered = f
                .render_view(
                    &LitView {
                        scene: self.scene,
                        history: self.history,
                        position: DVec3::new(-settings.camera * behind, 0.0, LAMP_DISTANCE),
                        rotation: Quat::IDENTITY,
                        projection: Projection {
                            fov_y: LAMP_FOV_Y,
                            near: 0.05,
                        },
                        lens: Lens {
                            shutter: settings.shutter,
                            glare: settings.glare.then_some(Glare { strength: 1.0 }),
                            distortion: settings.distortion.then_some(LensDistortion {
                                k1: 0.2,
                                k2: 0.0,
                                chromatic_aberration: 0.0,
                            }),
                            ..Lens::default()
                        },
                        camera_cut: i == 0 || (settings.cut && final_frame),
                        not_rendering_scene: false,
                        screenshot: final_frame
                            .then_some(ScreenshotRequest::Display { include_ui: false }),
                        texture_filter: TextureFilter::Hardware,
                        target: ViewTarget::Texture(&target),
                    },
                    &ViewLighting {
                        reference: settings.reference.then(ReferenceSettings::default),
                        debug_view: settings.debug_view,
                        ..ViewLighting::default()
                    },
                    &ViewOutput {
                        exposure: Exposure::Manual {
                            ev100: LAMP_EV100 - settings.stops,
                        },
                        debug: OutputDebug::Linear,
                        reconstruction: settings.reconstruction,
                        ..ViewOutput::default()
                    },
                    &mut hooks,
                )
                .expect("render view");
            self.render_extent = rendered.render_extent;
            last = Some((id, f.end().expect("end frame")));
        }
        last_screenshot(&mut self.renderer, self.history, last).rgba
    }

    /// Renders like [`Self::run`] and panics unless the image is `sharp` smeared along x by the
    /// distance `settings` asks for, within the relative `tolerance` in length, in energy and
    /// in spread across the motion. Returns the image.
    fn streak(
        &mut self,
        name: &str,
        extent: [u32; 2],
        frames: u32,
        settings: LampSettings,
        sharp: &[f32],
        tolerance: f64,
    ) -> Vec<f32> {
        let image = self.run(extent, frames, settings);
        let got = Spread::of(&image, extent[0]);
        let sharp = Spread::of(sharp, extent[0]);
        let length = got.half_length(&sharp);
        let want = settings.half_length(extent[1]);
        log::info!("{name}: half length {length:.2} of {want:.2}, {got:?}, sharp {sharp:?}");
        assert!(
            (length / want - 1.0).abs() < tolerance,
            "{name}: half length {length:.2} of {want:.2}"
        );
        assert!(
            (got.variance[1] / sharp.variance[1] - 1.0).abs() < tolerance,
            "{name}: blur across the motion: {got:?}, sharp {sharp:?}"
        );
        // MetalFX's reconstruction of the moving lamp measured 0.29 px from its streak (Apple
        // M5), where DLSS and the plain paths stay within 0.1.
        let off_center = if cfg!(metalfx) && name == "ray reconstruction" {
            0.35
        } else {
            0.1
        };
        assert!(
            (got.center[0] - sharp.center[0]).abs() < off_center,
            "{name}: the streak is not centered on the frame: {got:?}, sharp {sharp:?}"
        );
        assert!(
            (got.energy / sharp.energy - 1.0).abs() < tolerance,
            "{name}: energy changes: {got:?}, sharp {sharp:?}"
        );
        image
    }
}

/// The streak at half the output size under ray reconstruction, where the platform offers it,
/// measured in output pixels.
fn check_blur_under_ray_reconstruction(lamp: &mut Lamp, moving: LampSettings) {
    if !enable_reconstruction(&mut lamp.renderer) {
        log::warn!("skipped ray reconstruction: the platform offers none here");
        return;
    }
    let extent = [640, 360];
    let frames = 16;
    let moving = LampSettings {
        reconstruction: Reconstruction::Upscale(UpscaleQuality::Fixed(UpscaleMode::Performance)),
        ..moving
    };
    let sharp = lamp.run(extent, frames, moving.closed());
    assert_eq!(lamp.render_extent, [320, 180]);
    // Its energy moves by about 8% from one run to the next. Half the length, which render
    // pixels in place of output pixels would give, is still far outside this.
    let tolerance = 0.15;
    lamp.streak(
        "ray reconstruction",
        extent,
        frames,
        moving,
        &sharp,
        tolerance,
    );
}

/// A see-through lamp lies in no G-buffer, so only its front layer can blur it: `render_view`
/// smears it by its coverage's share of the distance the shutter says.
#[test]
fn render_view_blurs_a_see_through_lamp_by_its_coverage() {
    let _serial = serial();
    let coverage = 0.3;
    let mut lamp = Lamp::with_material(Material {
        base_color: [0.0; 3],
        specular_weight: 0.0,
        emission_color: [1.0; 3],
        emission_luminance: 0.9 / orr::orr_output::exposure_from_ev100(LAMP_EV100),
        geometry_opacity: coverage,
        alpha_mode: Material::BLEND,
        ..Material::default()
    });
    let extent = [320, 240];
    let frames = 4;
    let moving = LampSettings {
        lamp: 6.0,
        camera: 0.0,
        shutter: 1.0,
        cut: false,
        scene_reset: false,
        reference: false,
        hooks: false,
        reconstruction: Reconstruction::Off,
        glare: false,
        distortion: false,
        stops: 0.0,
        debug_view: LightingDebugView::None,
    };
    // Presence is stochastic per pixel, so the images are averaged over runs: over 8 a blurred
    // image's energy came out 11% from the sharp one's, over 32 within 5%.
    let mut average = |settings: LampSettings| {
        let mut sum = vec![0.0; 4 * (extent[0] * extent[1]) as usize];
        for _ in 0..32 {
            for (s, v) in sum.iter_mut().zip(lamp.run(extent, frames, settings)) {
                *s += v / 32.0;
            }
        }
        Spread::of(&sum, extent[0])
    };
    let sharp = average(moving.closed());
    let blurred = average(moving);
    let length = blurred.half_length(&sharp);
    let want = f64::from(coverage) * moving.half_length(extent[1]);
    log::info!("half length {length:.2} of {want:.2}, {blurred:?}, sharp {sharp:?}");
    assert!(
        (length / want - 1.0).abs() < 0.1,
        "half length {length:.2} of {want:.2}"
    );
    assert!(
        (blurred.energy / sharp.energy - 1.0).abs() < 0.1,
        "energy changes: {blurred:?}, sharp {sharp:?}"
    );
    drop(lamp);
    device().collect_garbage();
    assert_clean();
}

/// `render_view` smears a moving lamp along its motion by the distance the shutter says, in
/// output pixels at any render extent, leaves still views alone to the byte, and shows no blur
/// where motion vectors or the view's purpose rule it out. The reference keeps its glare, and a
/// debug view shows no glare or distortion.
#[test]
fn render_view_blurs_what_moves_while_the_shutter_is_open() {
    let _serial = serial();
    let mut lamp = Lamp::new();
    let extent = [320, 240];
    let frames = 4;
    let moving = LampSettings {
        lamp: 3.0,
        camera: 0.0,
        shutter: 0.5,
        cut: false,
        scene_reset: false,
        reference: false,
        hooks: false,
        reconstruction: Reconstruction::Off,
        glare: false,
        distortion: false,
        stops: 0.0,
        debug_view: LightingDebugView::None,
    };
    let sharp = lamp.run(extent, frames, moving.closed());
    let lit = |image: &[f32]| {
        image
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[1] > 0.0)
            .count()
    };
    assert_eq!(lit(&sharp), 8 * 8, "a sharp lamp is its near face");

    // Without ray reconstruction the images repeat exactly.
    let tolerance = 0.04;
    let blurred = lamp.streak("lamp", extent, frames, moving, &sharp, tolerance);
    let quarter = LampSettings {
        shutter: 0.25,
        ..moving
    };
    lamp.streak(
        "quarter shutter",
        extent,
        frames,
        quarter,
        &sharp,
        tolerance,
    );
    // Past lighting's camera jump distance, which resets its history but is no cut.
    let camera = LampSettings {
        lamp: 0.0,
        camera: 2.2,
        shutter: 1.0,
        ..moving
    };
    lamp.streak("camera", extent, frames, camera, &sharp, tolerance);

    let hooked = LampSettings {
        hooks: true,
        ..moving
    };
    assert!(
        lamp.run(extent, frames, hooked) == blurred,
        "hooks that draw nothing change the blur"
    );
    let still = LampSettings {
        lamp: 0.0,
        ..moving
    };
    assert!(
        lamp.run(extent, frames, still) == sharp,
        "the open shutter changes a still view"
    );
    let cut = LampSettings {
        cut: true,
        ..moving
    };
    assert!(lamp.run(extent, frames, cut) == sharp, "a cut smears");
    let scene_reset = LampSettings {
        scene_reset: true,
        ..moving
    };
    assert!(
        lamp.run(extent, frames, scene_reset) == sharp,
        "a scene's lighting reset before a frame that skips the view smears its next render"
    );
    let reference = LampSettings {
        reference: true,
        ..moving
    };
    let accumulated = Spread::of(&lamp.run(extent, frames, reference), extent[0]);
    let sharp_spread = Spread::of(&sharp, extent[0]);
    assert!(
        accumulated.half_length(&sharp_spread) < 1.0,
        "the reference smears: {accumulated:?}, sharp {sharp_spread:?}"
    );

    check_blur_under_ray_reconstruction(&mut lamp, moving);

    let glared = LampSettings {
        glare: true,
        stops: GLARE_STOPS,
        ..moving.closed()
    };
    let spread = lit(&lamp.run(extent, frames, glared));
    assert!(spread > lit(&sharp), "glare leaves {spread} pixels lit");
    let reference_plain = reference.closed();
    let reference_glared = LampSettings {
        glare: true,
        stops: GLARE_STOPS,
        ..reference_plain
    };
    let plain = lit(&lamp.run(extent, frames, reference_plain));
    let spread = lit(&lamp.run(extent, frames, reference_glared));
    assert!(
        spread > plain,
        "the reference's glare leaves {spread} pixels lit of {plain}"
    );
    let distorted = LampSettings {
        distortion: true,
        ..moving.closed()
    };
    assert!(
        lamp.run(extent, frames, distorted) != sharp,
        "the lens's distortion changes nothing"
    );
    let debug_view = LampSettings {
        debug_view: LightingDebugView::DirectOnly,
        stops: GLARE_STOPS,
        ..moving.closed()
    };
    let lensed = LampSettings {
        shutter: moving.shutter,
        glare: true,
        distortion: true,
        ..debug_view
    };
    assert!(
        lamp.run(extent, frames, lensed) == lamp.run(extent, frames, debug_view),
        "a debug view shows the lens"
    );

    drop(lamp);
    device().collect_garbage();
    assert_clean();
}
