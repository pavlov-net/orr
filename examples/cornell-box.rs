//! Cornell Box 2026 by Jakub Boksansky (CC0, <https://boksajak.github.io/blog/CornellBox2026>),
//! after the Cornell Box of Cornell University: a pendant behind 48 twisted fins, a glazed
//! ceramic block, an iridescent metal ribbon and a solid glass block in a box open towards +Z,
//! under a striped studio environment. The scene cooks at startup as one model, its glass
//! tracing as a dielectric by its clusters' class, with no cook cache. The keys 1 to 7 switch
//! between the glTF's cameras, and each averages its frames in a scene-referred hook. Windowed
//! runs denoise with DLSS ray reconstruction where NGX is available, and an overlay shows frame
//! and GPU pass times.
//!
//! `cornell-box [--assets DIR] [--camera NAME] [--reference] [--photons N] [--caustic-history N]
//! [--caustic-jitter F] [--no-vsync] [--frames N] [--headless] [--out file.png]`: `DIR` holds
//! the scene's `.gltf` and `.exr`; without it both download from its page's repository into a
//! directory under the OS temp directory, where later runs find them. `NAME` is the glTF camera to
//! start from. `--reference` renders the accumulation reference at the scene's published 64
//! bounces. The caustic options set `CausticSettings::photons`, `max_temporal_samples` and
//! `jitter`. Headless runs render 960 x 540, for 120 frames without `--frames`, and write the last
//! frame as a PNG; a windowed run needs `--frames` to write one.

use std::path::{Path as File, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::gpu::{
    AddressMode, Filter, Format, MemoryKind, QueueKind, SamplerDesc, TextureDesc, TextureMemory,
    TextureUsage, TimelinePoint,
};
use orr::lighting::{CausticSettings, ReferenceSettings, SceneLightingSettings, ViewLighting};
use orr::math::{Affine3, DVec3, Mat3, Vec3};
use orr::output::{
    AccumulatedImage, Accumulator, Display, DisplayRequest, HookPass, ScreenshotRequest, UiPass,
    ViewOutput,
};
use orr::pack::layout::CameraSource;
use orr::pack::{AffineRows, AssetId, Target, names};
use orr::scene::{
    DomeGpu, FrameTime, GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Lens, PackSource,
    Projection, RendererDesc, SceneDesc, TextureFilter, TransformGroupDesc,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_cook::{
    ArchiveSpec, AssetSpec, GltfSettings, Manifest, MeshSettings, Source, TextureSettings, Usage,
};
use orr_examples::changes::{Movers, Path};
use orr_examples::fetch::download_all;
use orr_examples::overlay::Overlay;
use orr_examples::perf::Perf;
use orr_examples::window::{KeyCode, Window};
use orr_examples::{
    Capture, Options, Workers, assert_clean, device, enable_reconstruction, fixed_time,
    init_logging, mount_at,
};

const HEADLESS_EXTENT: [u32; 2] = [1920, 1080];
const HEADLESS_FRAMES: u64 = 120;
/// The frame id the scene is created in, after the pack has mounted.
const FIRST_FRAME: u64 = 500;
/// Frames before averaging starts, while exposure settles.
const ACCUMULATE_AFTER: u32 = 30;
const DEFAULT_CAMERA: &str = "camera_front";
/// The keys that pick a camera, in the order of the glTF scene's nodes.
const CAMERA_KEYS: [KeyCode; 7] = [
    KeyCode::Digit1,
    KeyCode::Digit2,
    KeyCode::Digit3,
    KeyCode::Digit4,
    KeyCode::Digit5,
    KeyCode::Digit6,
    KeyCode::Digit7,
];
const BOX: &str = "box";
const STUDIO: &str = "studio";
/// The scene and its environment in the repository of the page that links them.
const FILES_URL: &str = "https://raw.githubusercontent.com/boksajak/boksajak.github.io/\
     2834b215bc86ee7b3c209ac55950ed9f7c3904eb/files/cornell_box_2026/";
const BOX_FILE: &str = "Cornell_Box_2026_Slatted_Pendant.gltf";
const STUDIO_FILE: &str = "Cornell_Striped_Studio_4K.exr";
/// The default grid would round the 12 mm emitter and the fins.
const POSITION_STEP_LOG2: i8 = -14;
/// The source map is 4096 x 2048, and its stripes show around the box.
const STUDIO_EDGE: u32 = 2048;
/// The scene's renders read the map at `u = 0.5 - atan2(z, x) / 2 pi`, a mirror image of the
/// cook's `u = 0.5 + atan2(x, -z) / 2 pi`.
const STUDIO_FROM_WORLD: Mat3 = Mat3::from_cols(Vec3::NEG_Z, Vec3::Y, Vec3::NEG_X);
/// A ray through the glass block can reflect inside it many times.
const DIELECTRIC_DEPTH: u32 = 16;
const MAX_BOUNCES: u32 = 8;
const REFERENCE_DEPTH: u32 = 64;

fn main() {
    init_logging();
    let options = Options::from_args();
    if let Some(c) = run(&options) {
        let path = options.out_path("cornell-box");
        c.save_png(&path);
        log::info!("wrote {}", path.display());
    }
    assert_clean();
}

/// The first file in `dir` with extension `ext`.
fn asset(dir: &File, ext: &str) -> PathBuf {
    std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.expect("directory entry").path())
        .find(|p| p.extension().is_some_and(|e| e == ext))
        .unwrap_or_else(|| panic!("no .{ext} in {}", dir.display()))
}

/// Cooks the scene and the environment into a pack in memory.
fn cook(gltf: PathBuf, studio: PathBuf) -> Arc<[u8]> {
    let started = Instant::now();
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![
                AssetSpec {
                    name: BOX.into(),
                    source: Source::Gltf {
                        path: gltf,
                        settings: GltfSettings {
                            // The file's `asset.version` is the scene's own, 6.4.
                            ignore_version: true,
                            mesh: MeshSettings {
                                position_step_log2: POSITION_STEP_LOG2,
                                ..MeshSettings::default()
                            },
                            ..GltfSettings::default()
                        },
                    },
                },
                AssetSpec {
                    name: STUDIO.into(),
                    source: Source::Texture {
                        path: studio,
                        settings: TextureSettings {
                            usage: Usage::Environment {
                                light_threshold: None,
                                max_lights: 0,
                            },
                            max_size: Some(STUDIO_EDGE),
                            ..TextureSettings::default()
                        },
                    },
                },
            ],
        )],
    };
    let mut cooked = orr_cook::cook(&manifest, &Default::default()).expect("cook");
    // A camera the cook leaves out says why here.
    for w in cooked.report.assets.iter().flat_map(|a| &a.warnings) {
        log::warn!("{w}");
    }
    log::info!("cooked in {:.1} s", started.elapsed().as_secs_f64());
    cooked.memory.remove(0)
}

/// The caustics the command line asks for.
fn caustic_settings(options: &Options) -> CausticSettings {
    let defaults = CausticSettings::default();
    CausticSettings {
        photons: number(options, "--photons").unwrap_or(defaults.photons),
        max_temporal_samples: number(options, "--caustic-history")
            .unwrap_or(defaults.max_temporal_samples),
        jitter: number(options, "--caustic-jitter").unwrap_or(defaults.jitter),
        ..defaults
    }
}

/// The number after `flag`, if given.
fn number<T: std::str::FromStr<Err: std::fmt::Display>>(
    options: &Options,
    flag: &str,
) -> Option<T> {
    let v = options.value(flag)?;
    Some(
        v.parse()
            .unwrap_or_else(|e| panic!("{flag} takes a number: {e}")),
    )
}

/// Runs the example; headless runs and windowed runs with `--out` and `--frames` return their
/// last frame.
fn run(options: &Options) -> Option<Capture> {
    let (gltf, studio) = match options.value("--assets") {
        Some(dir) => {
            let dir = File::new(dir);
            (asset(dir, "gltf"), asset(dir, "exr"))
        }
        None => {
            let dir = download_all("cornell-box", FILES_URL, &[BOX_FILE, STUDIO_FILE]);
            (dir.join(BOX_FILE), dir.join(STUDIO_FILE))
        }
    };
    let reference = options.has("--reference");
    let title = |camera: &CameraSource| format!("orr cornell-box: {}", camera.name);

    let gpu = device();
    let mut window = (!options.headless).then(|| Window::new("orr cornell-box", 1920, 1080));
    let desc = RendererDesc::default();
    let mut display = window.as_ref().map(|w| {
        Display::new(
            gpu,
            w.window_handle(),
            w.display_handle(),
            &DisplayRequest {
                vsync: !options.has("--no-vsync"),
                ..DisplayRequest::default()
            },
            desc.frames_in_flight,
        )
        .expect("display")
    });
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    let recorded = std::env::var_os("ORR_REC").is_some();
    if recorded || !options.headless && !reference {
        enable_reconstruction(&mut renderer);
    }
    let _workers = Workers::machine(renderer.loading());
    // Across the floor before the glass block, under the pendant and in `camera_caustics`.
    let ball = Path {
        from: Vec3::new(0.28, 0.08, 0.0),
        velocity: Vec3::new(-0.15, 0.0, 0.04),
        size: 0.08,
    };
    let mut movers = Movers::load(&mut renderer, [None, None, Some(ball), None], 0.0);
    let (mount, mut frame) = mount_at(
        &mut renderer,
        PackSource::Memory(cook(gltf, studio)),
        FIRST_FRAME,
    );
    // The glTF's cameras, in the order of its scene's nodes.
    let cameras: Vec<CameraSource> = renderer
        .layout(mount, AssetId::from_name(&names::layout(BOX)))
        .expect("the scene's layout")
        .partitions
        .into_iter()
        .flat_map(|p| p.cameras)
        .collect();
    let wanted = options.value("--camera").unwrap_or(DEFAULT_CAMERA);
    let mut current = cameras
        .iter()
        .position(|c| c.name == wanted)
        .unwrap_or_else(|| {
            let names: Vec<&str> = cameras.iter().map(|c| c.name.as_str()).collect();
            panic!("no camera {wanted}; the scene has {names:?}")
        });
    if let Some(w) = window.as_mut() {
        w.set_title(&title(&cameras[current]));
    }

    let scene = renderer
        .create_scene(
            &SceneDesc {
                global_instances: 8,
                ..SceneDesc::default()
            },
            &SceneLightingSettings {
                caustics: caustic_settings(options),
                ..SceneLightingSettings::default()
            },
        )
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);
    let model = renderer
        .model(mount, AssetId::from_name(BOX))
        .expect("the scene's model");
    let studio = renderer
        .dome(mount, AssetId::from_name(STUDIO))
        .expect("the studio's map");
    // A dome of the scene only turns.
    let mut environment = gpu
        .gpu_malloc::<DomeGpu>(MemoryKind::Upload, 1, "environment")
        .expect("environment");
    environment.as_mut_slice().expect("environment")[0] = DomeGpu {
        map: studio.map,
        sampler: gpu
            .sampler(&SamplerDesc {
                mag: Filter::Linear,
                min: Filter::Linear,
                mip: Filter::Linear,
                address: [AddressMode::ClampToEdge; 3],
                ..SamplerDesc::default()
            })
            .expect("environment sampler"),
        color: studio.color.to_array(),
        primaries: studio.primaries.into(),
        from_world: AffineRows::from(Affine3::from_mat3(STUDIO_FROM_WORLD)).rows,
        ..bytemuck::Zeroable::zeroed()
    };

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
            kind: GroupKind::Placements,
            anchor: DVec3::ZERO,
        })
        .expect("transform group");
    w.transforms(group, 0, 1).expect("transforms")[0] = Affine3::IDENTITY.into();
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
    w.set_environment(environment.gpu());
    drop(w);
    f.end().expect("end frame");

    let headless_target = options.headless.then(|| {
        let [w, h] = options.extent(HEADLESS_EXTENT);
        gpu.create_texture(
            &TextureDesc::d2(
                Format::Rgba8Unorm,
                w,
                h,
                TextureUsage::STORAGE | TextureUsage::SAMPLED,
            ),
            TextureMemory::Dedicated,
            "cornell-box target",
        )
        .expect("headless target")
    });
    let lighting = ViewLighting {
        max_bounces: if reference {
            REFERENCE_DEPTH
        } else {
            MAX_BOUNCES
        },
        dielectric_depth: if reference {
            REFERENCE_DEPTH
        } else {
            DIELECTRIC_DEPTH
        },
        reference: reference.then(ReferenceSettings::default),
        ..ViewLighting::default()
    };
    let capture = options.headless || options.out.is_some();
    let mut average = Accumulator::new(
        gpu,
        desc.frames_in_flight,
        ACCUMULATE_AFTER,
        AccumulatedImage::Mean,
    )
    .expect("accumulator");
    let mut overlay = Overlay::new(desc.frames_in_flight);
    let mut perf = Perf::default();
    let frames = options
        .frames
        .or_else(|| options.headless.then_some(HEADLESS_FRAMES));
    let started = Instant::now();
    let mut previous = 0.0;
    let mut last: Option<(u64, TimelinePoint)> = None;
    let mut camera_cut = false;
    for i in 0.. {
        if frames.is_some_and(|n| i >= n) {
            break;
        }
        if let Some(w) = window.as_mut() {
            if !w.pump_showing_paths(&renderer) {
                break;
            }
            for key in w.take_keys() {
                let picked = CAMERA_KEYS.iter().position(|&k| k == key);
                if let Some(picked) = picked.filter(|&p| p < cameras.len() && p != current) {
                    current = picked;
                    camera_cut = true;
                    average.restart(ACCUMULATE_AFTER);
                    w.set_title(&title(&cameras[current]));
                }
            }
        }
        let camera = &cameras[current];
        let final_frame = frames.is_some_and(|n| i + 1 == n);
        // A headless run's clock steps by a fixed amount, so its readout's GPU pass times alone
        // measure anything.
        if final_frame && options.headless {
            log::info!(
                "last readout of GPU pass times:
{}",
                perf.figures()
            );
        }
        // Headless runs step a fixed clock, so they repeat exactly.
        let t = if options.headless {
            fixed_time(i).absolute
        } else {
            started.elapsed().as_secs_f64()
        };
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + t,
            delta: (t - previous) as f32,
        };
        perf.add(t - previous, renderer.stats());
        previous = t;

        let mut f = renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
        let id = f.id();
        let telemetry = f.exposure_telemetry(history);
        let (extent, target) = match (&headless_target, f.display()) {
            (Some(t), _) => (options.extent(HEADLESS_EXTENT), ViewTarget::Texture(t)),
            (None, Some((resolved, extent))) => {
                let averaged = average.frames();
                let text = perf.readout(
                    &camera.name,
                    extent,
                    &resolved,
                    telemetry.as_ref(),
                    averaged,
                );
                overlay.layout(extent, time, &text);
                (extent, ViewTarget::Display)
            }
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        let position = camera.position;
        let view = LitView {
            scene,
            history,
            position,
            rotation: camera.rotation,
            projection: Projection {
                fov_y: camera.frame.fov_y(),
                near: camera.near,
            },
            lens: Lens::default(),
            camera_cut,
            not_rendering_scene: false,
            screenshot: (capture && final_frame)
                .then_some(ScreenshotRequest::Display { include_ui: false }),
            texture_filter: TextureFilter::Hardware,
            target,
        };
        let output = ViewOutput::default();
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        movers.update(&mut f.scene(scene).expect("scene writer"));
        f.update_scenes(&mut |_| {}).expect("update scenes");
        let mut average = average
            .hook(f.id(), extent, false)
            .expect("accumulate hook");
        let mut ui = |pass: &mut UiPass<'_, '_>| overlay.paint(pass, id);
        let mut hooks = ViewHooks {
            scene_referred: Some(&mut average as &mut dyn FnMut(&mut HookPass<'_, '_>)),
            ui: Some(&mut ui),
            ..ViewHooks::default()
        };
        let rendered = f
            .render_view(&view, &lighting, &output, &mut hooks)
            .expect("render view");
        // A headless run waits for its path pipelines, so each frame runs the ones made for
        // exactly what its scene and settings ask for.
        assert!(
            !options.headless || rendered.exact_paths,
            "a frame ran path pipelines that hold more than its view asked for"
        );
        camera_cut = false;
        last = Some((id, f.end().expect("end frame")));
    }

    if let Some(d) = display.as_ref() {
        d.wait_idle();
    }
    if let Some((_, point)) = last {
        gpu.queue(QueueKind::Render)
            .expect("render queue")
            .wait(point, Duration::from_secs(10))
            .expect("wait");
    }
    let captured = last
        .filter(|_| capture)
        .and_then(|(id, _)| renderer.screenshots(history, id).pop())
        .map(|shot| Capture::from_screenshot(&shot));
    drop(average);
    drop(overlay);
    drop(headless_target);
    drop(environment);
    drop(display);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    captured
}
