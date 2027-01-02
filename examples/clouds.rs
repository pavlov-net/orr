//! The planet's sky and clouds seen from the ground up to orbit. `--view NAME` picks a [`VIEWS`]
//! entry, `--sun DEGREES` the sun's elevation over the view's target, `--azimuth DEGREES`
//! its bearing clockwise from north, `--ev EV100` the exposure,
//! `--seed N`, `--cover X`, `--ice X` and `--convection X` the weather.
//! `--clear` leaves the clouds out, `--calm` stops the wind,
//! `--clock S` starts the clouds S seconds in and `--rate X` runs them X times real time.
//! `--drift X` moves the camera east X degrees per second, independently of the wind.
//! In a window, moving or looking takes over from the drift. WASD flies, Q and E sink and rise,
//! Shift flies faster and dragging with the right mouse button looks around. On macOS a left
//! click also locks the pointer until Escape. Keys 1 to 8 restart the views in [`VIEWS`] order.
//! `--still` stops the drift and wind and averages frames while the camera rests.
//! `--reconstruction` selects the denoiser and render resolution, `--reference` path traces the clouds,
//! and `--extent WxH` sizes the window, a headless run's image or a film. `--record FILE` writes a film
//! instead of opening a window (`orr_examples::film` describes its flags).

use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::gpu::{Format, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint};
use orr::lighting::{MediaSettings, ReferenceSettings, SceneLightingSettings, ViewLighting};
use orr::math::{Affine3, DVec3, Vec2, Vec3};
use orr::output::{
    Accumulator, DisplayRequest, Exposure, HookPass, Reconstruction, Screenshot, ScreenshotRequest,
    ViewOutput,
};
use orr::pack::material::Material;
use orr::pack::{AssetId, Target};
use orr::scene::{
    FrameTime, GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Light, PackSource, Projection,
    RendererDesc, SceneDesc, TextureFilter, TransformGroupDesc,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_atmosphere::presets::solar_disc;
use orr_atmosphere::{AtmosphereState, ClearAir, CloudState, Clouds, Wind};
use orr_cook::{ArchiveSpec, AssetSpec, Manifest, MeshSettings, Source};
use orr_examples::linked_clouds::KERNELS;
use orr_examples::mesh::MeshBuilder;
use orr_examples::planet::{self, Geodetic, PlanetCamera};
use orr_examples::window::{KeyCode, Window};
use orr_examples::{
    LensSwitches, Options, StartingReconstruction, Workers, assert_clean, device, fixed_time,
    mount_at, sea, spawn_cook, weather,
};

const GROUND: &str = "ground";

const HEADLESS_EXTENT: [u32; 2] = [960, 540];
const HEADLESS_FRAMES: u64 = 120;
/// The frame id the scene is created in, after the pack has mounted.
const FIRST_FRAME: u64 = 500;
/// Frames a still camera renders before it starts averaging, while exposure settles.
const ACCUMULATE_AFTER: u32 = 30;
/// A path through a dense cloud spends a bounce at each droplet.
const REFERENCE_DEPTH: u32 = 32;
/// The exposure of sunlit clouds: a black sky in view would brighten a metered one.
const EV100: f32 = 14.5;

/// A camera and the sun over its target.
struct View {
    name: &'static str,
    key: KeyCode,
    camera: PlanetCamera,
    /// The sun's elevation over the target, and its azimuth clockwise from north, degrees.
    sun: [f32; 2],
    /// Degrees of longitude per second.
    drift: f64,
}

const fn at(latitude: f64, longitude: f64, height: f64) -> Geodetic {
    Geodetic::new(latitude, longitude, height)
}

const VIEWS: [View; 8] = [
    View {
        name: "orbit",
        key: KeyCode::Digit1,
        camera: planet::SPACE,
        sun: [24.0, 5.0],
        drift: 0.02,
    },
    View {
        name: "limb",
        key: KeyCode::Digit2,
        camera: PlanetCamera {
            eye: at(-45.2, 178.2, 400_000.0),
            target: at(-30.0, 160.0, 30_000.0),
            fov_y: 0.6,
        },
        sun: [40.0, 55.0],
        drift: 0.02,
    },
    View {
        name: "terminator",
        key: KeyCode::Digit3,
        camera: PlanetCamera {
            eye: at(-45.2, 178.2, 400_000.0),
            target: at(-36.0, 165.0, 0.0),
            fov_y: 0.8,
        },
        sun: [2.0, 300.0],
        drift: 0.02,
    },
    View {
        name: "globe",
        key: KeyCode::Digit4,
        camera: PlanetCamera {
            eye: at(-30.0, 178.0, 20_000_000.0),
            // Off the vertical, along which the camera has no up.
            target: at(-27.0, 178.0, 0.0),
            fov_y: 0.6,
        },
        sun: [50.0, 55.0],
        drift: 0.02,
    },
    View {
        name: "low",
        key: KeyCode::Digit5,
        camera: PlanetCamera {
            eye: at(-42.0, 174.0, 500.0),
            target: at(-41.8, 174.0, 5_200.0),
            fov_y: 1.05,
        },
        sun: [30.0, 53.0],
        drift: 0.0,
    },
    View {
        name: "above",
        key: KeyCode::Digit6,
        camera: PlanetCamera {
            eye: at(-42.0, 174.0, 6_500.0),
            target: at(-41.8, 174.0, 1_500.0),
            fov_y: 1.05,
        },
        sun: [30.0, 53.0],
        drift: 0.002,
    },
    View {
        name: "ground",
        key: KeyCode::Digit7,
        camera: PlanetCamera {
            eye: at(-42.40, 173.69, 2.0),
            target: at(-42.30, 173.69, 3_800.0),
            fov_y: 1.1,
        },
        sun: [40.0, 115.0],
        drift: 0.0,
    },
    View {
        name: "flight",
        key: KeyCode::Digit8,
        camera: PlanetCamera {
            eye: at(-42.40, 173.69, 2_400.0),
            target: at(-42.30, 173.69, 1_200.0),
            fov_y: 0.94,
        },
        sun: [29.0, 68.0],
        drift: 0.001,
    },
];

fn main() {
    orr_examples::run(example);
}

fn example() {
    let options = Options::from_args_or_record();
    if let Some(c) = run(&options) {
        options.save("clouds", |path| c.save(path));
    }
    assert_clean();
}

/// The direction toward a sun at `elevation` over `at` and `azimuth` clockwise from north, degrees.
fn sun_over(at: Geodetic, [elevation, azimuth]: [f32; 2]) -> Vec3 {
    let up = planet::up(at.position());
    let pole = planet::up(Geodetic::new(90.0, 0.0, 0.0).position());
    let north = (pole - up * pole.dot(up)).normalize();
    let east = north.cross(up);
    let (se, ce) = f64::from(elevation).to_radians().sin_cos();
    let (sa, ca) = f64::from(azimuth).to_radians().sin_cos();
    (up * se + (north * ca + east * sa) * ce)
        .normalize()
        .as_vec3()
}

/// Runs the example; headless runs and runs with `--out` return their last frame.
pub(crate) fn run(options: &Options) -> Option<Screenshot> {
    let water = sea::deep_water();
    let pack = spawn_cook(move || cook(water));
    let gpu = device();
    let reference = options.has("--reference");
    let still = options.headless || options.has("--still");
    let reconstruction = if reference || (still && options.value("--reconstruction").is_none()) {
        Reconstruction::Off
    } else {
        options.reconstruction()
    };
    let starting = (reconstruction != Reconstruction::Off).then(StartingReconstruction::new);
    let name = options.value("--view").unwrap_or("orbit");
    let mut shot = VIEWS
        .iter()
        .find(|v| v.name == name)
        .unwrap_or_else(|| panic!("no view {name}"));
    let title = |view: &View| format!("orr clouds: {}", view.name);
    let mut window = (!options.headless).then(|| {
        Window::for_run(options, &title(shot), options.extent([1920, 1080])).lock_on_click()
    });
    let desc = RendererDesc {
        kernels: &KERNELS,
        ..RendererDesc::default()
    };
    let mut display = window
        .as_ref()
        .map(|w| w.open_display(gpu, &DisplayRequest::default(), desc.frames_in_flight));
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    let _workers = Workers::machine(renderer.loading());
    let history = renderer.create_view_history().expect("view history");

    let elevation = options
        .value("--sun")
        .map(|e| e.parse().expect("--sun takes degrees"));
    let bearing = options
        .value("--azimuth")
        .map(|a| a.parse().expect("--azimuth takes degrees"));
    let sunlight = |view: &View| {
        let [altitude, azimuth] = view.sun;
        let angles = [elevation.unwrap_or(altitude), bearing.unwrap_or(azimuth)];
        Light::Directional(solar_disc(sun_over(view.camera.target, angles)))
    };
    let extent = options.extent(HEADLESS_EXTENT);
    let atmosphere = orr_atmosphere::Atmosphere {
        ground_albedo: sea::deep_water_albedo(&water),
        ..planet::atmosphere()
    };
    let mut sky =
        AtmosphereState::new(&renderer.pipeline_jobs(), &atmosphere, 0).expect("atmosphere");
    sky.set_bake_at_ground(true);
    sky.set_trace_ground(true);
    let number = |name: &str, default: f32| {
        options.value(name).map_or(default, |v| {
            v.parse()
                .unwrap_or_else(|_| panic!("{name} takes a number"))
        })
    };
    let clear = ClearAir::new(gpu, &sky).expect("clear air");
    let weather = Clouds {
        seed: 4,
        cover: -0.15,
        ice: -0.35,
        convection: 0.45,
        ..weather::clouds()
    };
    let mut clouds = (!options.has("--clear")).then(|| {
        CloudState::new(
            &renderer.pipeline_jobs(),
            &Clouds {
                seed: options.value("--seed").map_or(weather.seed, |s| {
                    s.parse().expect("--seed takes an unsigned integer")
                }),
                cover: number("--cover", weather.cover),
                ice: number("--ice", weather.ice),
                convection: number("--convection", weather.convection),
                wind: if options.has("--calm") {
                    Wind::CALM
                } else {
                    weather.wind
                },
                ..weather
            },
        )
        .expect("clouds")
    });

    let (mount, mut frame) = mount_at(
        &mut renderer,
        PackSource::Memory(pack.join().expect("cook")),
        FIRST_FRAME,
    );
    let scene = renderer
        .create_scene(&SceneDesc::default(), &SceneLightingSettings::default())
        .expect("scene");
    options.wait_for_paths(&mut renderer);
    let ground = renderer
        .model(mount, AssetId::from_name(GROUND))
        .expect("ground model");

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
        model: ground,
        copies: 1,
        transforms: group,
        first: 0,
        pose: None,
        material_set: None,
        flags: InstanceFlags::RASTER | InstanceFlags::RAY,
        rt_range: 1e8,
        animation_range: 0.0,
        user_tag: 0,
    })
    .expect("instances");
    let sun = w.add_light(&sunlight(shot)).expect("sun");
    sky.set_lights(&[sun]);
    sky.skip_fades();
    if let Some(c) = &clouds {
        w.set_environment(c.data());
        w.set_medium(c.data());
    } else {
        w.set_environment(clear.data());
        w.set_medium(clear.data());
    }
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
            "clouds target",
        )
        .expect("headless target")
    });
    let capture = options.headless || options.out.is_some();
    let ev100 = number("--ev", EV100);
    let [clock, rate, drift] = ["--clock", "--rate", "--drift"].map(|n| {
        options.value(n).map(|v| {
            v.parse::<f64>()
                .unwrap_or_else(|_| panic!("{n} takes a number"))
        })
    });
    let clock = clock.unwrap_or(0.0);
    let rate = rate.unwrap_or(1.0);
    let reconstructing = starting.is_some_and(|r| r.enable(&mut renderer));
    let lens = LensSwitches::new(options).lens();
    let mut average =
        Accumulator::new(gpu, desc.frames_in_flight, ACCUMULATE_AFTER).expect("accumulator");
    let mut lighting = ViewLighting {
        media: MediaSettings {
            chromatic_transmittance: true,
            ..MediaSettings::default()
        },
        ..ViewLighting::default()
    };
    if reference {
        lighting.reference = Some(ReferenceSettings::default());
        lighting.max_bounces = REFERENCE_DEPTH;
    }
    let frames = options
        .frames
        .or_else(|| options.headless.then_some(HEADLESS_FRAMES));
    let started = Instant::now();
    let mut previous = 0.0;
    let mut last: Option<(u64, TimelinePoint)> = None;
    let mut flight = None;
    let mut shot_start = 0.0;
    let mut camera_cut = false;
    for i in 0.. {
        if frames.is_some_and(|n| i >= n) {
            break;
        }
        let final_frame = frames.is_some_and(|n| i + 1 == n);
        let t = options.clock(i, started);
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + t,
            delta: (t - previous) as f32,
        };
        previous = t;
        if let Some(w) = window.as_mut() {
            if !w.pump_showing_paths(&renderer) {
                break;
            }
            for key in w.take_keys() {
                if let Some(view) = VIEWS.iter().find(|v| v.key == key) {
                    shot = view;
                    shot_start = t;
                    flight = None;
                    camera_cut = true;
                    w.set_title(&title(shot));
                }
            }
        }
        let mut preset = shot.camera;
        if !still && flight.is_none() {
            let east = (t - shot_start) * drift.unwrap_or(shot.drift);
            preset.eye.longitude += east;
            preset.target.longitude += east;
        }
        if let Some(w) = window.as_mut().filter(|_| options.record.is_none()) {
            let mut camera = flight.unwrap_or_else(|| preset.flight(shot.name));
            let moved = camera.fly(w, time.delta);
            if moved {
                flight = Some(camera);
            }
            if camera_cut || moved {
                average.restart(ACCUMULATE_AFTER);
            }
        }
        let camera = flight.map_or_else(|| preset.pose(), |c| c.pose());
        if let Some(clouds) = &mut clouds {
            clouds.set_clock(clock + if still { 0.0 } else { t * rate });
        }

        let mut f = renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
        let id = f.id();
        let (extent, view_target) = match (&headless_target, f.display()) {
            (Some(t), _) => (extent, ViewTarget::Texture(t)),
            (None, Some((_, extent))) => (extent, ViewTarget::Display),
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        if camera_cut {
            f.scene(scene)
                .expect("scene writer")
                .set_light(sun, &sunlight(shot))
                .expect("sun");
            sky.skip_fades();
        }
        let view = LitView {
            scene,
            history,
            position: camera.position,
            rotation: camera.rotation,
            projection: Projection::Centered {
                fov_y: camera.fov_y,
                near: 0.05,
            },
            lens,
            camera_cut,
            not_rendering_scene: false,
            screenshot: (capture && final_frame)
                .then_some(ScreenshotRequest::Display { include_ui: false }),
            texture_filter: TextureFilter::Hardware,
            target: view_target,
        };
        let output = ViewOutput {
            exposure: Exposure::Manual { ev100 },
            reconstruction,
            ..ViewOutput::default()
        };
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c| {
            if let Some(clouds) = &mut clouds {
                sky.record_with_clouds(c, &[], clouds)
                    .expect("cloud passes");
            } else {
                sky.record(c, &[]).expect("sky passes");
            }
        })
        .expect("update scenes");
        let mut average = average
            .hook(f.id(), extent, false)
            .expect("accumulate hook");
        let mut hooks = ViewHooks {
            scene_referred: (still && !reconstructing)
                .then_some(&mut average as &mut dyn FnMut(&mut HookPass<'_, '_>)),
            ..ViewHooks::default()
        };
        f.render_view(&view, &lighting, &output, &mut hooks)
            .expect("render view");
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
        .and_then(|(id, _)| renderer.screenshots(history, id).pop());
    drop(average);
    drop(headless_target);
    drop(display);
    drop(clouds);
    drop(clear);
    drop(sky);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    captured
}

/// The planet's surface around the anchor, in rings whose spacing grows with their distance, out
/// past the horizon of the highest orbit and all the way around.
fn cook(water: Material) -> Arc<[u8]> {
    const SPOKES: u32 = 192;
    /// The first ring's distance from the anchor, m, and how much farther each next ring is.
    const FIRST: f64 = 200.0;
    const GROWTH: f64 = 1.05;
    const WIDEST: f64 = 0.02;
    /// Short of the antipode, where the rings would close to a point.
    const LAST: f64 = 0.9999 * std::f64::consts::PI;
    let mut angles = vec![0.0, FIRST / planet::RADIUS];
    while let [.., a, b] = angles[..]
        && b < LAST
    {
        angles.push((b + ((b - a) * GROWTH).min(WIDEST)).min(LAST));
    }
    let mut mesh = MeshBuilder::default();
    mesh.grid(0, SPOKES, angles.len() as u32 - 1, |i, j| {
        let (st, ct) = angles[j as usize].sin_cos();
        let (sp, cp) = (f64::from(i) / f64::from(SPOKES) * std::f64::consts::TAU).sin_cos();
        let n = DVec3::new(st * cp, ct, -st * sp);
        let half = (0.5 * angles[j as usize]).sin();
        let p = DVec3::new(n.x, -2.0 * half * half, n.z) * planet::RADIUS;
        (p.as_vec3(), n.as_vec3(), Vec2::new(i as f32, j as f32))
    });
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![AssetSpec {
                name: GROUND.into(),
                source: Source::Mesh {
                    mesh: mesh.finish(),
                    materials: vec![water],
                    settings: MeshSettings::default(),
                },
            }],
        )],
    };
    orr_cook::cook(&manifest, &Default::default())
        .expect("cook")
        .memory
        .remove(0)
}
