//! An open sea on the planet, from the surface to orbit: `orr_ocean`'s cascades displace rings
//! of patches that follow the camera out to the horizon, shaded by its `OceanSurface`, with a
//! buoy riding the waves on a surface query. `--wind M_PER_S` sets the wind, `--sun DEGREES` the
//! sun's elevation, and `--still` holds the camera and the sea and averages the frames.
//! `--height M` raises the camera, `--look PITCH,AZIMUTH` turns it from the buoy to that many
//! degrees over the horizontal and clockwise from north, and `--fov DEGREES` sets its vertical
//! field of view. `--climb` raises the camera from there to orbit, a minute in a window, with the
//! horizon toward the sun near the top of the image; a headless run stops at that many heights
//! (`--climb N`) and saves an image of each. `--dive` puts the camera under the surface, looking up at the buoy across the
//! sunlight, and `--size WxH` sizes a headless run's image.

use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::gpu::{Format, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint};
use orr::lighting::{MediaSettings, ReferenceSettings, SceneLightingSettings, ViewLighting};
use orr::math::camera::rh::view;
use orr::math::{Affine3, Mat3, Vec2, Vec3};
use orr::output::{
    AccumulatedImage, Accumulator, AutoExposure, Display, DisplayRequest, Exposure, HookPass,
    Screenshot, ScreenshotRequest, ViewOutput,
};
use orr::pack::material::Material;
use orr::pack::{AssetId, Target};
use orr::scene::{
    FrameTime, GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Light, PackSource, ProducerId,
    Projection, RendererDesc, SceneDesc, TextureFilter, TransformGroupDesc,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_atmosphere::AtmosphereState;
use orr_atmosphere::presets::solar_disc;
use orr_cook::{ArchiveSpec, AssetSpec, Manifest, MeshSettings, Source};
use orr_examples::linked_ocean::{KERNELS, displacement, surface};
use orr_examples::mesh::MeshBuilder;
use orr_examples::planet::{self, Geodetic};
use orr_examples::scene::direction;
use orr_examples::sea::{self, Sea};
use orr_examples::window::Window;
use orr_examples::{
    Capture, LensSwitches, Options, Workers, assert_clean, device, fixed_time, mount_at,
};
use orr_ocean::{Ocean, OceanQueries, Spectrum};

const SEABED: &str = "seabed";
const BUOY: &str = "buoy";
const WATER: ProducerId = ProducerId(0);

const HEADLESS_EXTENT: [u32; 2] = [480, 270];
const HEADLESS_FRAMES: u64 = 120;
/// The frame id the scene is created in, after the pack has mounted.
const FIRST_FRAME: u64 = 500;
/// Frames a still camera renders before it starts averaging, while exposure settles.
const ACCUMULATE_AFTER: u32 = 30;
/// The reference's bounces and dielectric vertices.
const REFERENCE_DEPTH: u32 = 64;
const FOV_Y: f32 = 0.8;
/// The sun's elevation unless `--sun` gives one, and its azimuth, degrees.
const SUN: [f32; 2] = [14.0, 25.0];
/// How far under the resting surface the diving camera is, m.
const DIVE_DEPTH: f32 = 3.0;
/// m.
const SEA_DEPTH: f32 = 60.0;
/// Half the seabed's width, m: past it the water hides the bottom.
const SEABED_HALF: f32 = 6000.0;
/// Where the buoy rests: 300 km out from the planet's anchor.
const BUOY_AT: Geodetic = Geodetic::new(-43.6, 177.0, 0.0);
/// The height `--climb` ends at, m, and how long it takes in a window, s.
const ORBIT_HEIGHT: f32 = 400_000.0;
const CLIMB_SECONDS: f64 = 60.0;
/// The eye's height, m, over which rays march through the air: from there the horizon lies about
/// as far as the aerial-perspective LUT reaches, and from higher its slices are too far apart to
/// hold the air's lowest kilometers.
const MARCH_ABOVE: f32 = 1_000.0;
/// The camera's speed along its circle around the buoy, radians per second.
const ORBIT_RATE: f64 = 0.03;

fn main() {
    let options = Options::from_args();
    if let Some(c) = run(&options) {
        let path = options.out_path("ocean");
        c.save_png(&path);
        log::info!("wrote {}", path.display());
    }
    assert_clean();
}

/// The camera at time `t` and what it looks at, m from the buoy with y up, x east and -z north:
/// on a circle around the buoy, or under the surface beside it, looking up at it across the
/// light from `sun`.
fn camera(t: f64, height: f32, dive: bool, sun: Vec3) -> (Vec3, Vec3) {
    if dive {
        // Across the sun's azimuth, so the sun lights the scene from the side of the frame.
        let across = Vec2::new(-sun.z, sun.x).normalize() * 6.0;
        return (Vec3::new(across.x, -DIVE_DEPTH, across.y), Vec3::ZERO);
    }
    let angle = t * ORBIT_RATE;
    let eye = Vec3::new(angle.sin() as f32 * 30.0, height, angle.cos() as f32 * 30.0);
    (eye, Vec3::Y)
}

/// Runs the example; headless runs and runs with `--out` return their last frame.
pub(crate) fn run(options: &Options) -> Option<Capture> {
    let gpu = device();
    let mut window = (!options.headless).then(|| Window::new("orr ocean", 1920, 1080));
    let desc = RendererDesc {
        kernels: &KERNELS,
        ..RendererDesc::default()
    };
    let mut display = window.as_ref().map(|w| {
        Display::new(
            gpu,
            w.window_handle(),
            w.display_handle(),
            &DisplayRequest::default(),
            desc.frames_in_flight,
        )
        .expect("display")
    });
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    let _workers = Workers::machine(renderer.loading());
    let (mount, mut frame) = mount_at(&mut renderer, PackSource::Memory(cook()), FIRST_FRAME);

    let number = |name: &str, or: f32| {
        options.value(name).map_or(or, |v| {
            v.parse()
                .unwrap_or_else(|_| panic!("{name} takes a number"))
        })
    };
    let chart = sea::chart();
    let buoy_at = BUOY_AT.position();
    let (buoy_point, _) = chart.locate(buoy_at);
    // From east, up and south at the buoy to the planet's frame.
    let here = Mat3::from_cols_array_2d(&chart.axes(buoy_point).map(|a| a.as_vec3().to_array()));
    // The sun and the view are laid out over the buoy.
    let sun_here = direction([number("--sun", SUN[0]), SUN[1]]);
    let to_sun = here * sun_here;
    let extent = options.value("--size").map_or(HEADLESS_EXTENT, |s| {
        let (w, h) = s.split_once('x').expect("--size takes WxH");
        [w, h].map(|n| n.parse().expect("--size takes WxH"))
    });
    let atmosphere = planet::atmosphere();
    let mut sky = AtmosphereState::new(gpu, &atmosphere, 0).expect("atmosphere");
    let ocean = Ocean {
        spectrum: Spectrum {
            wind_speed: number("--wind", 9.0),
            wind_direction: 0.6,
            depth: SEA_DEPTH,
            ..Spectrum::default()
        },
        chart,
        ..Ocean::default()
    };
    let mut queries = OceanQueries::new(gpu, 1).expect("ocean queries");

    let scene = renderer
        .create_scene(
            &SceneDesc {
                global_instances: 4,
                ..SceneDesc::default()
            },
            &SceneLightingSettings::default(),
        )
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);
    let seabed = renderer
        .model(mount, AssetId::from_name(SEABED))
        .expect("seabed model");
    let buoy = renderer
        .model(mount, AssetId::from_name(BUOY))
        .expect("buoy model");

    frame += 1;
    let listed = [scene];
    let mut f = renderer
        .begin_frame(FrameDesc {
            time: fixed_time(frame),
            scenes: &listed,
            display: None,
        })
        .expect("begin frame");
    let ids = [displacement::OCEAN, surface::OCEAN];
    let mut sea = Sea::new(gpu, &mut f, scene, &ocean, WATER, ids).expect("sea");
    let mut w = f.scene(scene).expect("scene writer");
    let group = w
        .create_transform_group(&TransformGroupDesc {
            count: 2,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: buoy_at,
        })
        .expect("transform group");
    let resting = Affine3::from_mat3(here);
    w.transforms(group, 0, 2)
        .expect("transforms")
        .fill(resting.into());
    for (model, first) in [(seabed, 0), (buoy, 1)] {
        w.add_instances(&InstancesDesc {
            model,
            copies: 1,
            transforms: group,
            first,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: 20_000.0,
            animation_range: 0.0,
            user_tag: 0,
        })
        .expect("instances");
    }
    let sun = w
        .add_light(&Light::Directional(solar_disc(to_sun)))
        .expect("sun");
    sky.set_lights(&[sun]);
    w.set_environment(sky.data());
    w.set_medium(sky.data());
    sea.follow(&mut w, buoy_at).expect("move the water");
    drop(w);
    let id = f.id();
    f.update_scenes(&mut |c| {
        sea.record(c, 0.0).expect("ocean passes");
        queries
            .record(gpu, c, &sea.ocean, id, &[buoy_point])
            .expect("ocean query");
    })
    .expect("update scenes");
    // The buoy floats from the first frame shown, whose query has then come back.
    gpu.queue(QueueKind::Render)
        .expect("render queue")
        .wait(f.end().expect("end frame"), Duration::from_secs(10))
        .expect("wait");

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
            "ocean target",
        )
        .expect("headless target")
    });
    let capture = options.headless || options.out.is_some();
    let climb = options.value("--climb").map(|n| {
        let stops = n.parse::<u64>().expect("--climb takes a count of heights");
        assert!(stops > 1, "a climb stops at two heights or more");
        stops
    });
    let still = options.headless || options.has("--still");
    let dive = options.has("--dive");
    let lowest = number("--height", 4.0);
    let fov_y = options
        .value("--fov")
        .map_or(FOV_Y, |_| number("--fov", 0.0).to_radians());
    let look = options.value("--look").map(|v| {
        let (pitch, azimuth) = v.split_once(',').expect("--look takes PITCH,AZIMUTH");
        direction([pitch, azimuth].map(|a| a.parse().expect("--look takes degrees")))
    });
    let lens = LensSwitches::new(options).lens();
    let mut average = Accumulator::new(
        gpu,
        desc.frames_in_flight,
        ACCUMULATE_AFTER,
        AccumulatedImage::Mean,
    )
    .expect("accumulator");
    let lighting = if options.has("--reference") {
        ViewLighting {
            max_bounces: REFERENCE_DEPTH,
            dielectric_depth: REFERENCE_DEPTH,
            reference: Some(ReferenceSettings::default()),
            ..ViewLighting::default()
        }
    } else {
        ViewLighting::default()
    };
    let frames = options.frames.or_else(|| {
        options
            .headless
            .then_some(HEADLESS_FRAMES * climb.unwrap_or(1))
    });
    // The frames a headless climb spends at each height.
    let held = climb.filter(|_| options.headless).map(|stops| {
        let frames = frames.expect("a headless run's frames");
        (frames / stops).max(1)
    });
    let started = Instant::now();
    let mut shots = 0;
    let mut save = |shot: &Screenshot| {
        let path = options
            .out_path("ocean")
            .with_extension(format!("{shots:03}.png"));
        shots += 1;
        Capture::from_screenshot(shot).save_png(&path);
    };
    let mut previous = 0.0;
    let mut last: Option<(u64, TimelinePoint)> = None;
    // The buoy's placement, from the newest query that has come back.
    let mut afloat = resting;
    for i in 0.. {
        if frames.is_some_and(|n| i >= n) {
            break;
        }
        if let Some(w) = window.as_mut()
            && !w.pump_showing_paths(&renderer)
        {
            break;
        }
        let final_frame = frames.is_some_and(|n| i + 1 == n);
        // Headless runs step a fixed clock, so they repeat exactly.
        let t = if options.headless {
            fixed_time(i).absolute
        } else {
            started.elapsed().as_secs_f64()
        };
        let delta = (t - previous) as f32;
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + t,
            delta,
        };
        previous = t;
        let arrives = held.is_some_and(|n| i > 0 && i.is_multiple_of(n));
        let leaves = held.is_some_and(|n| (i + 1).is_multiple_of(n));
        if arrives {
            average.restart(ACCUMULATE_AFTER);
        }
        let climbed = match (climb, held) {
            (None, _) => 0.0,
            (Some(stops), Some(n)) => ((i / n) as f64 / (stops - 1) as f64).min(1.0),
            (Some(_), None) => (t / CLIMB_SECONDS).min(1.0),
        };
        let height = lowest * (ORBIT_HEIGHT / lowest).powf(climbed as f32);
        let (eye, target) = camera(if still { 0.0 } else { t }, height, dive, sun_here);
        let toward = if climb.is_some() {
            let dip = (planet::RADIUS / (planet::RADIUS + f64::from(height))).acos();
            let pitch = -(dip as f32 + 0.35 * fov_y).to_degrees();
            direction([pitch, SUN[1]])
        } else {
            look.unwrap_or(target - eye)
        };
        let position = buoy_at + (here * eye).as_dvec3();
        let lighting = ViewLighting {
            camera_medium: dive.then_some(sea.water),
            media: MediaSettings {
                ap_range: if height > MARCH_ABOVE {
                    0.0
                } else {
                    lighting.media.ap_range
                },
                ..lighting.media
            },
            ..lighting
        };

        let mut f = renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
        let id = f.id();
        let completed = f.completed();
        let (extent, view_target) = match (&headless_target, f.display()) {
            (Some(t), _) => (extent, ViewTarget::Texture(t)),
            (None, Some((_, extent))) => (extent, ViewTarget::Display),
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        if let Some(q) = queries.take(f.completed()).pop() {
            let s = q.samples[0];
            let up = Vec3::from(s.normal);
            let along = Vec3::X.cross(up).normalize();
            afloat = Affine3::from_mat3(here)
                * Affine3::from_cols(along.cross(up), up, along, s.height * Vec3::Y);
        }
        let mut w = f.scene(scene).expect("scene writer");
        w.transforms(group, 1, 1).expect("transforms")[0] = afloat.into();
        sea.follow(&mut w, position).expect("move the water");
        drop(w);
        if i == 0 {
            sky.skip_fades();
        }
        let view = LitView {
            scene,
            history,
            position,
            rotation: view::look_at_quat(Vec3::ZERO, here * toward, here * Vec3::Y).inverse(),
            projection: Projection { fov_y, near: 0.05 },
            lens,
            camera_cut: arrives,
            not_rendering_scene: false,
            screenshot: (capture && (final_frame || leaves))
                .then_some(ScreenshotRequest::Display { include_ui: false }),
            texture_filter: TextureFilter::Hardware,
            target: view_target,
        };
        // Metered over the brighter half of the view, so black space around the planet doesn't
        // brighten the sea.
        let output = ViewOutput {
            exposure: Exposure::Auto(AutoExposure {
                filter: (0.5..=0.9).into(),
                ..AutoExposure::default()
            }),
            ..ViewOutput::default()
        };
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c| {
            sky.record(c, &[]).expect("sky passes");
            // A still camera's frames average, so its sea holds still too.
            sea.record(c, if still { 0.0 } else { delta })
                .expect("ocean passes");
            queries
                .record(gpu, c, &sea.ocean, id, &[buoy_point])
                .expect("ocean query");
        })
        .expect("update scenes");
        let mut average = average
            .hook(f.id(), extent, false)
            .expect("accumulate hook");
        let mut hooks = ViewHooks {
            scene_referred: still.then_some(&mut average as &mut dyn FnMut(&mut HookPass<'_, '_>)),
            ..ViewHooks::default()
        };
        f.render_view(&view, &lighting, &output, &mut hooks)
            .expect("render view");
        last = Some((id, f.end().expect("end frame")));
        if held.is_some() {
            for shot in renderer.screenshots(history, completed) {
                save(&shot);
            }
        }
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
        .and_then(|(id, _)| {
            let mut shots = renderer.screenshots(history, id);
            let last = shots.pop();
            shots.iter().for_each(&mut save);
            last
        })
        .map(|shot| Capture::from_screenshot(&shot));
    drop(average);
    drop(headless_target);
    drop(display);
    drop(queries);
    drop(sea);
    drop(sky);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    captured
}

/// The seabed and the buoy, each its own model, cooked into an in-memory pack. The buoy's
/// origin is its waterline.
fn cook() -> Arc<[u8]> {
    let sand = Material {
        base_color: orr_examples::rec2020([0.42, 0.38, 0.3]).to_array(),
        specular_roughness: 0.9,
        ..Material::default()
    };
    let paint = Material {
        base_color: orr_examples::rec2020([0.85, 0.12, 0.05]).to_array(),
        specular_roughness: 0.35,
        ..Material::default()
    };
    let steel = Material {
        base_color: orr_examples::rec2020([0.75, 0.75, 0.72]).to_array(),
        metalness: 1.0,
        specular_roughness: 0.3,
        ..Material::default()
    };

    let mut bed = MeshBuilder::default();
    bed.quad(
        0,
        [
            Vec3::new(-SEABED_HALF, -SEA_DEPTH, SEABED_HALF),
            Vec3::new(SEABED_HALF, -SEA_DEPTH, SEABED_HALF),
            Vec3::new(SEABED_HALF, -SEA_DEPTH, -SEABED_HALF),
            Vec3::new(-SEABED_HALF, -SEA_DEPTH, -SEABED_HALF),
        ],
        32,
    );
    let mut float = MeshBuilder::default();
    float.sphere(0, Vec3::new(0.0, 0.1, 0.0), 0.9, 24);
    float.cuboid(
        1,
        Vec3::new(-0.06, 0.8, -0.06),
        Vec3::new(0.06, 2.6, 0.06),
        2,
    );
    float.sphere(0, Vec3::new(0.0, 2.75, 0.0), 0.2, 12);

    let model = |name: &str, mesh: MeshBuilder, materials: Vec<Material>| AssetSpec {
        name: name.into(),
        source: Source::Mesh {
            mesh: mesh.finish(),
            materials,
            settings: MeshSettings::default(),
        },
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![
                model(SEABED, bed, vec![sand]),
                model(BUOY, float, vec![paint, steel]),
            ],
        )],
    };
    orr_cook::cook(&manifest, &Default::default())
        .expect("cook")
        .memory
        .remove(0)
}
