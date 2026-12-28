//! Crytek's Sponza atrium as the Khronos glTF Sample Assets' `Sponza` (Cryengine Limited License
//! Agreement, <https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza>), with
//! Alexandre Pestana's PBR textures: 262 k triangles in 103 primitives, 25 materials, three of
//! them alpha masked, and 69 textures. The scene cooks at startup as one model, with no cook
//! cache, and is lit by a sun through its open roof and `orr_atmosphere`'s sky, linked into
//! orr's kernels as its environment and medium. Frames average in a scene-referred hook while
//! the camera and the sun hold still. Windowed runs denoise with ray reconstruction where the
//! device has it, unless `--reconstruction` says otherwise, and an overlay shows frame and GPU
//! pass times.
//!
//! `sponza [--assets DIR] [--fabric] [--camera NAME] [--view x,y,z,yaw,pitch,fov]
//! [--sun ELEVATION,AZIMUTH] [--reference] [--extent WxH] [--reconstruction off|native|upscale]
//! [--light-reuse] [--candidates N] [--sparse-paths] [--raster]
//! [--stage-passes] [--no-vsync] [--sdr] [--grade FILE] [--frames N] [--update-block N] [--ev100 V]
//! [--headless] [--out file.png] [--out-hdr file.png]`: `DIR` holds the sample's `glTF` directory;
//! without it the files download from the sample's repository into a temporary directory, removed
//! once they cook. `--fabric` cooks the cloth as fabric, which the sample's opaque materials leave
//! out: translucent and with sheen, both colored by the cloth's own base color, and seen from both
//! sides. `NAME` is the view to start from, `--view` one logged by L. The sun's angles are in
//! degrees, its azimuth from -Z toward +X. `--reference` renders the accumulation reference at 64
//! bounces and 64 dielectric vertices. Keys 1 to 3 jump between the views, WASD moves, Q and E sink
//! and rise, shift moves faster and dragging with the right mouse button looks around. The arrow
//! keys move the sun. L logs the view as a `--view` value and appends it to `sponza-views.txt`
//! beside the executable. `--sdr` presents SDR even with the OS's HDR on, and H switches between
//! SDR and HDR. `--extent` sizes the window or the headless image, and `--reconstruction` turns ray
//! reconstruction off, has it denoise at the output size, or has it upscale too, the default in a
//! window; headless runs default to off. `--light-reuse` has the first vertices reuse light samples
//! across pixels and frames, and `--candidates N` sets how many candidates they draw, afresh or
//! into their reservoirs. `--stage-passes` times
//! each light reuse kernel in a pass of its own. `--grade FILE` grades the view from a text file
//! (`orr_examples::grade` describes it), reread whenever it changes and written with a starter
//! grade if it doesn't exist; C shows the view with or without it. Headless runs render 960 x 540
//! unless `--extent` says, for 120 frames without `--frames`, and write the last frame as a PNG; a
//! windowed run needs `--frames` to write one. `--out-hdr` also writes it as a 16-bit Rec.2100 PQ
//! PNG, as the display showed it: HDR from a window on an HDR display. `--sparse-paths` and
//! `--stage-passes` turn on `ViewLighting::sparse_paths` and `ViewLighting::stage_passes`, and
//! `--update-block` is `WorldCacheSettings::update_block`. `--raster` rasters the view in place of
//! tracing its camera rays.
//! `--ev100` fixes the exposure and drops local exposure, so images of two runs compare like with
//! like; a headless run's last frame logs the adapted exposure to pick it from.

use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::gpu::{Format, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint};
use orr::lighting::{
    LightReuse, ReferenceSettings, SceneLightingSettings, ViewLighting, WorldCacheSettings,
};
use orr::math::{Affine3, DVec3, Vec3};
use orr::output::{
    AccumulatedImage, Accumulator, AutoExposure, Display, DisplayRequest, Exposure, Gt7Params,
    HookPass, LocalExposure, MeterWeights, Reconstruction, ScreenshotRequest, UiPass, ViewOutput,
};
use orr::pack::{AssetId, Target};
use orr::scene::{
    FrameTime, GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Lens, Light, PackSource,
    Projection, RendererDesc, SceneDesc, TextureFilter, TransformGroupDesc,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_atmosphere::presets::solar_disc;
use orr_atmosphere::{Atmosphere, AtmosphereState};
use orr_cook::{ArchiveSpec, AssetSpec, GltfSettings, Manifest, Source};
use orr_examples::changes::{Movers, Path as Way, level, scaled, seconds};
use orr_examples::fetch::{TempDir, download_all};
use orr_examples::fly::{Camera, note_view};
use orr_examples::grade::GradeFile;
use orr_examples::linked::KERNELS;
use orr_examples::overlay::Overlay;
use orr_examples::perf::Perf;
use orr_examples::scene::direction;
use orr_examples::window::{KeyCode, Window};
use orr_examples::{
    Capture, Options, Workers, assert_clean, device, enable_reconstruction, fixed_time,
    init_logging, mount_at,
};
use serde_json::{Value, json};

const HEADLESS_EXTENT: [u32; 2] = [960, 540];
const WINDOW_EXTENT: [u32; 2] = [1920, 1080];
const HEADLESS_FRAMES: u64 = 120;
/// The frame id the scene is created in, after the pack has mounted.
const FIRST_FRAME: u64 = 500;
/// Frames before averaging starts, while exposure settles.
const ACCUMULATE_AFTER: u32 = 30;
const SPONZA: &str = "sponza";
/// The sample's `glTF` directory at a fixed commit, so the scene does not change under the run.
const FILES_URL: &str = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/\
     4995a638c96dbc94376d3d6164e70fee3ac7f7a2/Models/Sponza/glTF/";
const GLTF_FILE: &str = "Sponza.gltf";
/// `--fabric`'s patched glTF, beside the files the sample names.
const FABRIC_FILE: &str = "Sponza-fabric.gltf";
/// The cloth's materials in the sample's glTF, which names none: the three swags along the
/// upper gallery and the three curtains below them.
const CLOTH: RangeInclusive<usize> = 14..=19;
const DIFFUSE_TRANSMISSION: &str = "KHR_materials_diffuse_transmission";
const SHEEN: &str = "KHR_materials_sheen";
/// The cloth's `diffuseTransmissionFactor`.
const CLOTH_TRANSMISSION: f64 = 0.5;
/// The cloth's `sheenRoughnessFactor`.
const CLOTH_SHEEN_ROUGHNESS: f64 = 0.5;
/// The scene's lowest vertex, m, where the atmosphere's ground plane sits.
const FLOOR: f64 = -1.012;
/// The sun's default elevation and azimuth, degrees: down the court's long axis from +X,
/// so the sun reaches the narrow court's floor.
const SUN_ANGLES: [f32; 2] = [70.0, 70.0];
/// Degrees per second the arrow keys move the sun.
const SUN_RATE: f32 = 30.0;
/// The view's histogram, with a mid-gray card under the sun weighed in, so the sunlit court
/// holds while most of the view is in shade.
const METER: MeterWeights = MeterWeights {
    histogram: 0.75,
    dome: 0.0,
    directional: 0.25,
};
/// The sunlit floor sits about 6 stops above the shaded arcades, more than one exposure holds;
/// local exposure brings them halfway together, as an eye adapting to each would.
const LOCAL_EXPOSURE: LocalExposure = LocalExposure { strength: 0.5 };
/// GT7 with a stronger look than its reference: a longer, steeper toe that sinks the shadows, a
/// shoulder from 30% of the peak that rolls the highlights off sooner, and more of the
/// per-channel curve, which bends bright colors toward white.
const TONEMAP: Gt7Params = Gt7Params {
    blend_ratio: 0.4,
    fade_start: 0.98,
    fade_end: 1.16,
    alpha: 0.25,
    mid_point: 0.7,
    linear_section: 0.3,
    toe_strength: 1.6,
};
const WALK_SPEED: f32 = 2.0;
const NEAR: f32 = 0.05;
const REFERENCE_DEPTH: u32 = 64;
/// The keys that jump between the views, in `views`' order.
const VIEW_KEYS: [KeyCode; 3] = [KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3];

/// The named views.
fn views() -> [Camera; 3] {
    [
        Camera::looking(
            "atrium",
            Vec3::new(6.0, 1.0, -0.4),
            Vec3::new(-10.0, 2.1, -0.4),
            60.0,
        ),
        Camera::looking(
            "gallery",
            Vec3::new(9.5, 5.4, 3.9),
            Vec3::new(-9.0, 4.9, 3.6),
            60.0,
        ),
        Camera::looking(
            "roof",
            Vec3::new(-3.0, 0.4, 0.0),
            Vec3::new(2.0, 10.0, 1.0),
            70.0,
        ),
    ]
}

fn main() {
    init_logging();
    let options = Options::from_args();
    if let Some(c) = run(&options) {
        let path = options.out_path("sponza");
        c.save_png(&path);
        log::info!("wrote {}", path.display());
    }
    assert_clean();
}

/// `--sun`'s value: `elevation,azimuth` in degrees.
fn parse_sun(value: &str) -> [f32; 2] {
    let v: Vec<f32> = value
        .split(',')
        .map(|x| x.trim().parse().expect("a --sun angle"))
        .collect();
    v.try_into().expect("--sun takes elevation,azimuth")
}

/// The sun moved by the held arrow keys over `dt` seconds.
fn steer_sun(window: &Window, [elevation, azimuth]: [f32; 2], dt: f32) -> [f32; 2] {
    let step = SUN_RATE * dt;
    [
        (elevation + step * window.axis(KeyCode::ArrowUp, KeyCode::ArrowDown)).clamp(-90.0, 90.0),
        (azimuth + step * window.axis(KeyCode::ArrowRight, KeyCode::ArrowLeft)).rem_euclid(360.0),
    ]
}

fn read_json(path: &Path) -> Value {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_slice(&bytes).expect("glTF JSON")
}

/// The files `gltf` names: its buffers and images.
fn gltf_files(gltf: &Value) -> Vec<String> {
    ["buffers", "images"]
        .iter()
        .flat_map(|key| gltf[key].as_array().expect("glTF buffers and images"))
        .map(|v| v["uri"].as_str().expect("a file uri").to_owned())
        .collect()
}

/// Makes the cloth translucent and gives it sheen, each from the cloth's own base color, and
/// draws both its faces.
fn fabric(gltf: &mut Value) {
    for m in CLOTH {
        let material = &mut gltf["materials"][m];
        let pbr = &material["pbrMetallicRoughness"];
        let texture = pbr["baseColorTexture"].clone();
        let factor = pbr["baseColorFactor"]
            .as_array()
            .expect("a base color factor")[..3]
            .to_vec();
        material["doubleSided"] = true.into();
        material["extensions"] = json!({
            DIFFUSE_TRANSMISSION: {
                "diffuseTransmissionFactor": CLOTH_TRANSMISSION,
                "diffuseTransmissionColorFactor": factor,
                "diffuseTransmissionColorTexture": texture,
            },
            SHEEN: {
                "sheenColorFactor": factor,
                "sheenColorTexture": texture,
                "sheenRoughnessFactor": CLOTH_SHEEN_ROUGHNESS,
            },
        });
    }
    let used = &mut gltf["extensionsUsed"];
    if used.is_null() {
        *used = json!([]);
    }
    let used = used.as_array_mut().expect("extensionsUsed");
    used.extend([DIFFUSE_TRANSMISSION, SHEEN].map(Value::from));
}

/// The scene's glTF, from `--assets` or downloaded into a temporary directory. With `--fabric`
/// it is a patched copy in a temporary directory, beside copies of the files it names.
fn fetch(options: &Options) -> (PathBuf, Option<TempDir>) {
    let assets = options.value("--assets").map(Path::new);
    let fabric_on = options.has("--fabric");
    if let Some(dir) = assets.filter(|_| !fabric_on) {
        return (dir.join(GLTF_FILE), None);
    }
    let temp = TempDir::new("orr-sponza");
    let gltf = temp.0.join(GLTF_FILE);
    match assets {
        Some(dir) => {
            let names = gltf_files(&read_json(&dir.join(GLTF_FILE)));
            for name in names.iter().map(String::as_str).chain([GLTF_FILE]) {
                let (from, to) = (dir.join(name), temp.0.join(name));
                std::fs::copy(&from, &to).unwrap_or_else(|e| panic!("{}: {e}", from.display()));
            }
        }
        None => {
            download_all(FILES_URL, &[GLTF_FILE], &temp.0);
            download_all(FILES_URL, &gltf_files(&read_json(&gltf)), &temp.0);
        }
    }
    if !fabric_on {
        return (gltf, Some(temp));
    }
    let mut json = read_json(&gltf);
    fabric(&mut json);
    let patched = temp.0.join(FABRIC_FILE);
    std::fs::write(&patched, serde_json::to_vec(&json).expect("glTF JSON"))
        .unwrap_or_else(|e| panic!("{}: {e}", patched.display()));
    (patched, Some(temp))
}

/// Cooks the scene into a pack in memory.
fn cook(gltf: PathBuf) -> Arc<[u8]> {
    let started = Instant::now();
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![AssetSpec {
                name: SPONZA.into(),
                source: Source::Gltf {
                    path: gltf,
                    settings: GltfSettings::default(),
                },
            }],
        )],
    };
    let pack = orr_cook::cook(&manifest, &Default::default())
        .expect("cook")
        .memory
        .remove(0);
    log::info!("cooked in {:.1} s", started.elapsed().as_secs_f64());
    pack
}

/// Runs the example; headless runs and windowed runs with `--out` and `--frames` return their
/// last frame.
fn run(options: &Options) -> Option<Capture> {
    let views = views();
    let mut camera = match (options.value("--view"), options.value("--camera")) {
        (Some(view), _) => Camera::parse(view),
        (None, wanted) => {
            let wanted = wanted.unwrap_or(views[0].name);
            *views.iter().find(|c| c.name == wanted).unwrap_or_else(|| {
                let names: Vec<&str> = views.iter().map(|c| c.name).collect();
                panic!("no view {wanted}; the example has {names:?}")
            })
        }
    };
    let mut sun = options.value("--sun").map_or(SUN_ANGLES, parse_sun);
    let reference = options.has("--reference");
    let update_block = options.value("--update-block").map_or_else(
        || WorldCacheSettings::default().update_block,
        |v| v.parse().expect("--update-block takes a power of two"),
    );
    let fixed_ev100 = options
        .value("--ev100")
        .map(|v| v.parse::<f32>().expect("--ev100 takes a number"));
    let extent = options.extent(if options.headless {
        HEADLESS_EXTENT
    } else {
        WINDOW_EXTENT
    });
    let asked = options.value("--reconstruction");
    let reconstruction = match asked {
        Some("off") => Reconstruction::Off,
        Some("native") => Reconstruction::Dlaa,
        Some("upscale") => Reconstruction::default(),
        Some(other) => panic!("--reconstruction {other}: expected off, native or upscale"),
        None if options.headless || reference => Reconstruction::Off,
        None => Reconstruction::default(),
    };
    assert!(
        !reference || reconstruction == Reconstruction::Off,
        "--reference renders without reconstruction"
    );
    let title = |camera: &Camera| format!("orr sponza: {}", camera.name);
    let (gltf, downloaded) = fetch(options);

    let gpu = device();
    let mut window =
        (!options.headless).then(|| Window::new(&title(&camera), extent[0], extent[1]));
    let desc = RendererDesc {
        kernels: &KERNELS,
        ..RendererDesc::default()
    };
    let request = |hdr: bool| DisplayRequest {
        hdr,
        vsync: !options.has("--no-vsync"),
        ..DisplayRequest::default()
    };
    let mut hdr = !options.has("--sdr");
    let mut grade = options
        .value("--grade")
        .map(|p| GradeFile::new(Path::new(p), TONEMAP));
    let mut display = window.as_ref().map(|w| {
        Display::new(
            gpu,
            w.window_handle(),
            w.display_handle(),
            &request(hdr),
            desc.frames_in_flight,
        )
        .expect("display")
    });
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    if reconstruction != Reconstruction::Off || std::env::var_os("ORR_REC").is_some() {
        let on = enable_reconstruction(&mut renderer);
        assert!(
            on || asked.is_none(),
            "no ray reconstruction here, which --reconstruction asks for"
        );
    }
    let _workers = Workers::machine(renderer.loading());
    let ball = |x: f32, y: f32, z: f32, velocity: Vec3| {
        Some(Way {
            from: Vec3::new(x, y, z),
            velocity,
            size: 0.4,
        })
    };
    // At walking pace over the court's floor, which lies about 1 m under the origin.
    let mut movers = Movers::load(
        &mut renderer,
        [
            ball(-1.0, FLOOR as f32 + 0.45, -2.2, Vec3::Z * 1.4),
            ball(1.0, FLOOR as f32 + 0.45, 1.6, Vec3::NEG_Z * 1.0),
            ball(2.6, 0.0, -1.6, Vec3::Z * 0.6),
            None,
        ],
        0.0,
    );
    let (mount, mut frame) = mount_at(&mut renderer, PackSource::Memory(cook(gltf)), FIRST_FRAME);
    drop(downloaded);

    let mut sky = AtmosphereState::new(
        gpu,
        &Atmosphere::earth(DVec3::new(0.0, FLOOR, 0.0), Vec3::Y),
        0,
    )
    .expect("atmosphere");
    // The sun is in the sky from the first frame that records it.
    sky.skip_fades();
    let scene = renderer
        .create_scene(
            &SceneDesc {
                global_instances: 8,
                ..SceneDesc::default()
            },
            &SceneLightingSettings {
                world_cache: WorldCacheSettings {
                    update_block,
                    ..WorldCacheSettings::default()
                },
                ..SceneLightingSettings::default()
            },
        )
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);
    let model = renderer
        .model(mount, AssetId::from_name(SPONZA))
        .expect("the scene's model");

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
    let sun_light = w
        .add_light(&Light::Directional(solar_disc(direction(sun))))
        .expect("sun");
    sky.set_lights(&[sun_light]);
    w.set_environment(sky.data());
    w.set_medium(sky.data());
    drop(w);
    f.end().expect("end frame");

    let headless_target = options.headless.then(|| {
        let [w, h] = extent;
        gpu.create_texture(
            &TextureDesc::d2(
                Format::Rgba8Unorm,
                w,
                h,
                TextureUsage::STORAGE | TextureUsage::SAMPLED,
            ),
            TextureMemory::Dedicated,
            "sponza target",
        )
        .expect("headless target")
    });
    let lighting = if reference {
        ViewLighting {
            max_bounces: REFERENCE_DEPTH,
            dielectric_depth: REFERENCE_DEPTH,
            reference: Some(ReferenceSettings::default()),
            ..ViewLighting::default()
        }
    } else {
        let defaults = ViewLighting::default();
        let reuse = LightReuse::default();
        let candidates = options
            .value("--candidates")
            .map(|n| n.parse().expect("--candidates N"));
        ViewLighting {
            light_reuse: options.has("--light-reuse").then(|| LightReuse {
                candidates: candidates.unwrap_or(reuse.candidates),
                ..reuse
            }),
            sparse_paths: options.has("--sparse-paths"),
            stage_passes: options.has("--stage-passes"),
            traced_primary: !options.has("--raster"),
            primary_di_candidates: candidates.unwrap_or(defaults.primary_di_candidates),
            ..defaults
        }
        .exp_knobs()
    };
    let out_hdr = options.value("--out-hdr").map(PathBuf::from);
    let capture = options.headless || options.out.is_some() || out_hdr.is_some();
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
        // Headless runs step a fixed clock, so they repeat exactly.
        let t = if options.headless {
            fixed_time(i).absolute
        } else {
            started.elapsed().as_secs_f64()
        };
        let dt = t - previous;
        previous = t;
        if let Some(w) = window.as_mut() {
            if !w.pump_showing_paths(&renderer) {
                break;
            }
            let (was, sun_was) = (camera, sun);
            for key in w.take_keys() {
                let picked = VIEW_KEYS.iter().position(|&k| k == key);
                if let Some(&picked) = picked.and_then(|p| views.get(p)) {
                    camera = picked;
                    camera_cut = true;
                    w.set_title(&title(&camera));
                }
                if key == KeyCode::KeyL {
                    note_view("sponza", &camera);
                }
                if key == KeyCode::KeyH
                    && let Some(d) = display.as_mut()
                {
                    hdr = !hdr;
                    log::info!("HDR requested: {hdr}");
                    d.set_request(&request(hdr));
                }
                if let Some(g) = grade.as_mut() {
                    g.key(key);
                }
            }
            camera.fly(w, WALK_SPEED, dt as f32);
            if let Some(g) = grade.as_mut() {
                g.poll();
            }
            sun = steer_sun(w, sun, dt as f32);
            if camera_cut || camera != was || sun != sun_was {
                average.restart(ACCUMULATE_AFTER);
            }
        }
        let final_frame = frames.is_some_and(|n| i + 1 == n);
        // A headless run's clock steps by a fixed amount, so only its GPU pass times measure
        // anything.
        if final_frame {
            log::info!("last readout:\n{}", perf.all_figures());
        }
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + t,
            delta: dt as f32,
        };
        perf.add(dt, renderer.stats());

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
            (Some(t), _) => (extent, ViewTarget::Texture(t)),
            (None, Some((resolved, extent))) => {
                let mut label = format!("{}  sun {:.0}, {:.0} deg", camera.name, sun[0], sun[1]);
                if let Some(g) = &grade {
                    label += &format!("\n{}", g.status());
                }
                let text = perf.readout(
                    &label,
                    extent,
                    &resolved,
                    telemetry.as_ref(),
                    average.frames(),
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
        {
            let mut w = f.scene(scene).expect("scene writer");
            // Three degrees a second, about 700 times as fast as the real one.
            // In a recording's setting with `play`, a twentieth of a degree a frame, to and fro.
            let along = seconds("sun-moves").unwrap_or(0.0) as f32 * 3.0 + orr::play() * 0.05;
            let light = Light::Directional(solar_disc(direction([sun[0] - along, sun[1]])));
            w.set_light(sun_light, &scaled(&light, level("sun")))
                .expect("sun");
            movers.update(&mut w);
        }
        let view = LitView {
            scene,
            history,
            position,
            rotation: camera.rotation(),
            projection: Projection {
                fov_y: camera.fov_y,
                near: NEAR,
            },
            lens: Lens::default(),
            camera_cut,
            not_rendering_scene: false,
            screenshot: (capture && final_frame)
                .then_some(ScreenshotRequest::Display { include_ui: false }),
            texture_filter: TextureFilter::Hardware,
            target,
        };
        if final_frame && let Some(t) = telemetry.as_ref() {
            log::info!("exposure adapted_ev100 {:.3}", t.adapted_ev100);
        }
        let output = ViewOutput {
            exposure: fixed_ev100.map_or_else(
                || {
                    Exposure::Auto(AutoExposure {
                        references: Some(METER),
                        ..AutoExposure::default()
                    })
                },
                |ev100| Exposure::Manual { ev100 },
            ),
            reconstruction,
            local_exposure: if fixed_ev100.is_some() {
                None
            } else {
                Some(LOCAL_EXPOSURE)
            },
            grade: grade.as_ref().map_or_default(GradeFile::grade),
            gt7: grade.as_ref().map_or(TONEMAP, GradeFile::tonemap),
            ..ViewOutput::default()
        };
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c| sky.record(c, &[]).expect("sky passes"))
            .expect("update scenes");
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
        assert!(
            rendered.reconstruction.is_some()
                || reconstruction == Reconstruction::Off
                || asked.is_none()
                || std::env::var_os("ORR_REC").is_some(),
            "ray reconstruction runs at no extent as small as {extent:?}, which --reconstruction \
             asks for"
        );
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
    let shot = last
        .filter(|_| capture)
        .and_then(|(id, _)| renderer.screenshots(history, id).pop());
    if let (Some(shot), Some(path)) = (&shot, &out_hdr) {
        shot.save_png_pq(path)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        log::info!("wrote {}", path.display());
    }
    let captured = shot.map(|shot| Capture::from_screenshot(&shot));
    drop(average);
    drop(overlay);
    drop(headless_target);
    drop(display);
    drop(sky);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    captured
}
