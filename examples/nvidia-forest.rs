//! The forest content pack (MIT) of NVIDIA's forest ray tracing sample,
//! <https://github.com/nvpro-samples/vk_forest_ray_tracing>: 29 plants of seven species as
//! SpeedTree XML, 120 stones, branches, ferns and grasses as glTF, and the maps of a terrain 5 km
//! across, planted by the sample's rules: 500 large and 2,000 medium plants, 3,000 small ones and
//! 42,000 of ground cover on each hectare that grows them.
//!
//! `nvidia-forest --scene DIR [--pack FILE] [--cook-only] [--headless] [--frames N]
//! [--out file.png] [--view x,y,z,yaw,pitch,fov] [--stand x,z,yaw,pitch,fov] [--extent WxH]
//! [--ev100 EV] [--reconstruction off|native|upscale|quality|balanced|performance|ultra-performance]
//! [--frame-generation] [--no-vsync] [--no-grass]`: `DIR` holds `nvidia_forest.nvforest`. Without `--pack` the archives cook into a
//! temporary directory, removed when the run ends; with it they are kept as `FILE` and `FILE`'s
//! name with the part it holds beside it, and a later run cooks only what changed. `--cook-only`
//! exits once they are written. The ground is `orr_terrain`'s under the pack's materials, and so
//! is the grass between the pack's own plants, which `--no-grass` leaves out.
//!
//! The view is the configuration's until `--view` gives another, or `--stand` one from 1.7 m over
//! the ground. Key 1 jumps back to it, WASD moves, Q and E sink and rise, shift moves faster and
//! dragging with the right mouse button looks around; on macOS a left click also locks the pointer to
//! look around until Escape. C logs the view as a `--view` value and
//! appends it to `nvidia-forest-views.txt` beside the executable. Headless runs render 1920 x 1080,
//! for 600 frames without `--frames`, write the last frame as a PNG and log the GPU's time per
//! frame. `--ev100` fixes the exposure, which is automatic without it. `--reconstruction` picks
//! the ray reconstruction, where the device has one: without it a window's frames are upscaled at
//! the size that suits them and a headless run's go without. `--frame-generation` presents a generated
//! image between rendered frames, and F switches it. `--record FILE` writes a
//! film instead of opening a window (`orr_examples::film` describes its flags), of a walk ahead from
//! the view or along the path in `--path FILE` (`orr_examples::path`).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use orr::gpu::TimelinePoint;
use orr::gpu::{Format, MemoryKind, QueueKind, TextureDesc, TextureMemory, TextureUsage};
use orr::lighting::{SceneLightingSettings, ViewLighting};
use orr::math::{DVec3, Mat4, Vec2, Vec3};
use orr::output::{
    DisplayRequest, Exposure, LocalExposure, Reconstruction, Screenshot, ScreenshotRequest, UiPass,
    ViewOutput,
};
use orr::pack::Archive;
use orr::scene::{
    Budgets, FrameTime, Lens, Light, OpaquePass, PackSource, PoolSize, Projection, RendererDesc,
    SceneDesc, TextureFilter, Wind,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_atmosphere::{Atmosphere, AtmosphereState};
use orr_examples::fetch::TempDir;
use orr_examples::film::{self, Film};
use orr_examples::fly::{Camera, note_view};
use orr_examples::linked_forest::KERNELS;
use orr_examples::path::{AHEAD_SECONDS, CameraPath};
use orr_examples::perf::{frame_to_frame_ms, pass_times, percentile};
use orr_examples::window::{KeyCode, Window};
use orr_examples::{
    FrameGenerationSwitch, Options, Workers, assert_clean, device, enable_reconstruction,
    fixed_time, init_logging, mount_all_at, rec2020,
};

#[path = "nvidia-forest/config.rs"]
mod config;
#[path = "nvidia-forest/cover.rs"]
mod cover;
#[path = "nvidia-forest/ground.rs"]
mod ground;
#[path = "nvidia-forest/pack.rs"]
mod pack;
#[path = "nvidia-forest/planting.rs"]
mod planting;
#[path = "nvidia-forest/plants.rs"]
mod plants;
#[path = "nvidia-forest/props.rs"]
mod props;

use config::Config;
use plants::{Layout, Plants, Species};
use props::Props;

const HEADLESS_EXTENT: [u32; 2] = [1920, 1080];
const HEADLESS_FRAMES: u64 = 600;
/// The frame id the scene is created in, after the packs have mounted.
const FIRST_FRAME: u64 = 500;
/// m/s, eight times faster with shift.
const FLY_SPEED: f32 = 4.0;
/// m over the ground of an eye that `--stand` places.
const EYE_HEIGHT: f64 = 1.7;
/// Patches of trees, of each layer of the small plants and of each ring of props planted in a frame
/// at most, past the first and a jump.
const PATCHES: usize = 24;
/// The albedo of the ground past the terrain, linear Rec.709: a forest's.
const FAR_GROUND: [f32; 3] = [0.05, 0.07, 0.03];
/// The configuration's `maxDepth`.
const MAX_BOUNCES: u32 = 4;
/// The sky around the sun is stops brighter than the forest under it, more than one exposure
/// holds; local exposure brings them part of the way together.
const LOCAL_EXPOSURE: LocalExposure = LocalExposure { strength: 0.35 };
const MESH_POOL: u64 = 3 << 30;
const TEXTURE_POOL: u64 = 2 << 30;
/// Holds the records of every plant in the terrain's 25 km², so none stay hidden.
const INSTANCE_POOL: u64 = 512 << 20;
/// Parts and leaves of the plants near the camera that ray tracing holds apart. The first frame
/// asks for several times as many, before any frame has shown which plants stay hidden.
const PART_INSTANCES: u32 = 4 << 20;

fn main() {
    init_logging();
    let options = Options::from_args_or_record();
    if let Some(c) = run(&options) {
        options.save("nvidia-forest", |path| c.save(path));
    }
    // A cook alone makes no device.
    if !options.has("--cook-only") {
        assert_clean();
    }
}

/// Logs what the frames of `samples` took on the GPU and what the device's memory holds.
fn report(samples: &[orr::scene::FrameStats]) {
    let mut passes: Vec<(&str, f64)> = pass_times(samples.iter())
        .into_iter()
        .map(|(name, ms)| (name, percentile(&ms, 0.5)))
        .collect();
    passes.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let apart = frame_to_frame_ms(samples.iter());
    let listed = passes.iter().take(12).map(|(n, ms)| format!("{n} {ms:.2}"));
    log::info!(
        "{:.2} ms from one frame to the next in the median of {}; its passes, which overlap: {}",
        percentile(&apart, 0.5),
        apart.len(),
        listed.collect::<Vec<_>>().join(", ")
    );
    if let Some(last) = samples.last() {
        log::info!("{:?}, {:?}, {:?}", last.rt, last.cuts, last.tessellation);
    }
    let mib = |bytes: u64| bytes as f64 / f64::from(1 << 20);
    let local = device().memory_report().kind(MemoryKind::DeviceLocal).bytes;
    let labels = device().memory_breakdown().labels;
    let labels = labels.iter().filter(|l| l.kind == MemoryKind::DeviceLocal);
    let listed = labels
        .take(16)
        .map(|l| format!("{} {:.0}", l.label, mib(l.bytes)));
    log::info!(
        "{:.0} MiB of device memory: {}",
        mib(local),
        listed.collect::<Vec<_>>().join(", ")
    );
}

/// Runs the example; headless runs and windowed runs with `--out` and `--frames` return their
/// last frame.
fn run(options: &Options) -> Option<Screenshot> {
    let dir = options
        .value("--scene")
        .expect("--scene DIR names the pack");
    let config = Config::read(Path::new(dir));
    let flight = CameraPath::from_options(options);
    let seconds = flight.as_ref().map_or(AHEAD_SECONDS, CameraPath::seconds);
    let mut film = Film::new(options, seconds);
    let (path, temp) = match options.value("--pack") {
        Some(p) => {
            let p = PathBuf::from(p);
            if let Some(dir) = p.parent() {
                std::fs::create_dir_all(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            }
            (p, None)
        }
        None => {
            let temp = TempDir::new("orr-nvidia-forest");
            (temp.0.join("forest.orr"), Some(temp))
        }
    };
    let started = Instant::now();
    let (pack, ground, cover) = pack::ensure(&config, &path);
    log::info!("cooked in {:.0} s", started.elapsed().as_secs_f64());
    if options.has("--cook-only") {
        return None;
    }
    let standing = options.value("--stand").map(|v| {
        let at: Vec<&str> = v.splitn(3, ',').collect();
        let [x, z, turn] = at[..] else {
            panic!("--stand takes x,z,yaw,pitch,fov");
        };
        let [px, pz] = [x, z].map(|n| n.trim().parse().expect("--stand takes numbers"));
        let eye = ground.height(px, pz) + EYE_HEIGHT;
        let view = format!("{x},{eye:.2},{z},{turn}");
        log::info!("--view {view}");
        Camera::parse(&view)
    });
    let view = options.value("--view").map(Camera::parse);
    let mut camera = view.or(standing).unwrap_or(config.camera);
    let way = film.is_some().then(|| match flight {
        // A path of its own is in the world's heights, and a walk ahead follows the ground.
        Some(flight) => (flight, None),
        None => {
            let height = ground.height(camera.position.x, camera.position.z);
            (CameraPath::ahead(&camera), Some(height))
        }
    });

    let gpu = device();
    let extent = options.extent(HEADLESS_EXTENT);
    let mut window = options
        .windowed()
        .then(|| Window::new("orr nvidia-forest", extent[0], extent[1]).lock_on_click());
    let desc = RendererDesc {
        kernels: &KERNELS,
        cell_log2: u32::from(plants::CELL_LOG2),
        budgets: Budgets {
            mesh_page_pool: PoolSize::Bytes(MESH_POOL),
            texture_pool: PoolSize::Bytes(TEXTURE_POOL),
            instance_page_pool: INSTANCE_POOL,
            ..Budgets::default()
        },
        ..RendererDesc::default()
    };
    let request = DisplayRequest {
        vsync: !options.has("--no-vsync"),
        ..DisplayRequest::default()
    };
    let mut display = film::open_display(
        window.as_ref(),
        film.as_mut(),
        gpu,
        &request,
        extent,
        desc.frames_in_flight,
    );
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    let mut frame_generation = FrameGenerationSwitch::new(display.as_mut(), options);
    let reconstruction = options.reconstruction();
    if reconstruction != Reconstruction::Off {
        enable_reconstruction(&mut renderer);
    }
    let workers = Workers::machine(renderer.loading());

    let open = |p: &Path| Archive::open(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let all = plants::groups(&config);
    let species =
        (pack.species.iter()).map(|(name, p)| Species::read(&config, &all[name], &open(p)));
    let species: Vec<Species> = species.collect();
    let models = props::read(&config, &open(&pack.props));
    let files = [&pack.soils, &pack.props].into_iter();
    let files = files.chain(pack.species.iter().map(|s| &s.1));
    let sources = files.map(|p| PackSource::File(p.clone())).collect();
    let (mounts, mut frame) = mount_all_at(&mut renderer, sources, FIRST_FRAME);

    let layout = Layout::new(&config, &cover, &ground);
    let species = mounts[2..].iter().copied().zip(species).collect();
    let mut plants = Plants::new(&mut renderer, species, layout);
    let mut props = Props::new(
        &mut renderer,
        (mounts[1], models),
        &config,
        (&cover, &ground),
    );

    let atmosphere = Atmosphere {
        ground_albedo: rec2020(FAR_GROUND),
        ..Atmosphere::earth(DVec3::ZERO, Vec3::Y)
    };
    let mut sky = AtmosphereState::new(gpu, &atmosphere, 0).expect("atmosphere");
    sky.skip_fades();
    let scene_desc = SceneDesc {
        part_instances: Some(PART_INSTANCES),
        ..SceneDesc::default()
    };
    let scene = renderer
        .create_scene(&scene_desc, &SceneLightingSettings::default())
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);
    let mut soil = ground::Shown::new(
        &mut renderer,
        gpu,
        scene,
        (&open(&pack.soils), mounts[0]),
        !options.has("--no-grass"),
        (&ground, &cover),
        desc.frames_in_flight,
    );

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
    let planted = Instant::now();
    plants.update(&mut w, camera.position, usize::MAX);
    let seen = (extent[1], camera.fov_y);
    props.update(&mut w, camera.position, seen, usize::MAX);
    log::info!(
        "planted in {:.1} s: {}, {} props",
        planted.elapsed().as_secs_f64(),
        plants.status(),
        props.copies()
    );
    let sun = orr_atmosphere::presets::solar_disc(config.toward_sun());
    sky.set_lights(&[w.add_light(&Light::Directional(sun)).expect("sun")]);
    w.set_environment(sky.data());
    w.set_medium(sky.data());
    w.set_wind(&Wind {
        velocity: Vec2::new(config.wind, 0.0),
        ..Wind::default()
    });
    drop(w);
    f.end().expect("end frame");

    let headless_target = options.headless.then(|| {
        gpu.create_texture(
            &TextureDesc::d2(
                Format::Rgba8Unorm,
                extent[0],
                extent[1],
                TextureUsage::STORAGE | TextureUsage::SAMPLED,
            ),
            TextureMemory::Dedicated,
            "nvidia-forest target",
        )
        .expect("headless target")
    });
    let lighting = ViewLighting {
        max_bounces: MAX_BOUNCES,
        ..ViewLighting::default()
    };
    let ev100 = options
        .value("--ev100")
        .map(|ev| ev.parse().expect("--ev100 takes a number"));
    let output = ViewOutput {
        exposure: ev100.map_or_default(|ev100| Exposure::Manual { ev100 }),
        local_exposure: ev100.is_none().then_some(LOCAL_EXPOSURE),
        reconstruction,
        ..ViewOutput::default()
    };
    let capture = options.headless || options.out.is_some();
    let frames = options.frame_count(film.as_ref(), HEADLESS_FRAMES);
    let mut samples = Vec::<orr::scene::FrameStats>::new();
    let started = Instant::now();
    let mut previous = 0.0;
    let mut last: Option<(u64, TimelinePoint)> = None;
    let mut camera_cut = true;
    for i in 0.. {
        if frames.is_some_and(|n| i >= n) {
            break;
        }
        let t = options.clock(film.as_ref(), i, started);
        let before = std::mem::replace(&mut previous, t);
        let dt = t - before;
        if let (Some(film), Some((way, start))) = (&film, &way) {
            camera = way.at(film.film_seconds(i));
            if let Some(start) = start {
                camera.position.y += ground.height(camera.position.x, camera.position.z) - start;
            }
        }
        if let Some(w) = window.as_mut() {
            if !w.pump_showing_paths(&renderer) {
                break;
            }
            for key in w.take_keys() {
                match key {
                    KeyCode::Digit1 => {
                        camera = config.camera;
                        camera_cut = true;
                    }
                    KeyCode::KeyC => note_view("nvidia-forest", &camera),
                    _ => {}
                }
                if let Some(d) = display.as_mut() {
                    frame_generation.press(d, key);
                }
            }
            camera.fly(w, FLY_SPEED, dt as f32);
        }
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + t,
            delta: dt as f32,
        };
        let mut f = film::begin_frame(
            film.as_mut(),
            &mut renderer,
            FrameDesc {
                time,
                scenes: &listed,
                display: display.as_mut(),
            },
        );
        let id = f.id();
        let (extent, target) = match (&headless_target, f.display()) {
            (Some(t), _) => (extent, ViewTarget::Texture(t)),
            (None, Some((_, extent))) => (extent, ViewTarget::Display),
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        let projection = Projection {
            fov_y: camera.fov_y,
            near: config.near,
        };
        let seen = ground::Seen {
            eye: camera.position,
            forward: camera.rotation() * Vec3::NEG_Z,
            clip_from_eye: projection.clip_from_view(extent.into())
                * Mat4::from_quat(camera.rotation().inverse()),
            toward_sun: config.toward_sun(),
        };
        soil.write(&mut f, scene, seen);
        let mut w = f.scene(scene).expect("scene writer");
        let most = if camera_cut { usize::MAX } else { PATCHES };
        plants.update(&mut w, camera.position, most);
        props.update(&mut w, camera.position, (extent[1], camera.fov_y), most);
        drop(w);
        let final_frame = frames.is_some_and(|n| i + 1 == n);
        let view = LitView {
            scene,
            history,
            position: camera.position,
            rotation: camera.rotation(),
            projection,
            lens: Lens::default(),
            camera_cut,
            not_rendering_scene: false,
            screenshot: (capture && final_frame)
                .then_some(ScreenshotRequest::Display { include_ui: false }),
            texture_filter: TextureFilter::Hardware,
            target,
        };
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c| {
            sky.record(c, &[]).expect("sky passes");
            soil.record(c);
            plants.sway(c);
        })
        .expect("update scenes");
        let blades = soil.pipeline().map(|p| f.mesh_pipeline(p));
        let mut draw = |pass: &mut OpaquePass<'_, '_>| {
            if let Some(blades) = blades {
                soil.draw(pass, blades);
            }
        };
        let mut ui = |pass: &mut UiPass<'_, '_>| {
            if let Some(film) = &mut film {
                film.paint(pass, id);
            }
        };
        let mut hooks = ViewHooks {
            opaque: blades
                .is_some()
                .then_some(&mut draw as &mut dyn FnMut(&mut OpaquePass<'_, '_>)),
            ui: Some(&mut ui),
            ..ViewHooks::default()
        };
        f.render_view(&view, &lighting, &output, &mut hooks)
            .expect("render view");
        camera_cut = false;
        last = Some((id, f.end().expect("end frame")));
        let stats = renderer.stats();
        if 2 * i >= frames.unwrap_or(u64::MAX)
            && samples.last().is_none_or(|s| s.frame != stats.frame)
        {
            samples.push(stats.clone());
        }
    }
    if !samples.is_empty() {
        report(&samples);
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
    if let Some(film) = film {
        film.finish(&mut renderer, display.take().expect("the film's display"));
    }
    let captured = last
        .filter(|_| capture)
        .and_then(|(id, _)| renderer.screenshots(history, id).pop());
    drop(headless_target);
    drop(sky);
    drop(soil);
    drop(display);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    // Jobs left on the workers' queue can hold the archives open.
    drop(workers);
    drop(temp);
    captured
}
