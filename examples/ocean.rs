//! An open sea under the planet's sky: `orr_ocean`'s cascades displace rings of patches that
//! follow the camera, shaded by its `OceanSurface`, with a buoy riding the waves on a surface
//! query. `--wind M_PER_S` sets the wind, `--sun DEGREES` the sun's elevation, and `--still` holds
//! the camera and the sea and averages the frames. `--dive` puts the camera under the surface,
//! looking up at the buoy across the sunlight, and `--size WxH` sizes a headless run's image.
//!
//! Windowed runs denoise and upscale with the platform's ray reconstruction, from the render size
//! `--quality`, `--balanced`, `--performance` or `--ultra-performance` names, else the one that
//! suits the window. `--frame-generation` presents a generated image between rendered frames, and
//! F switches it. `--no-vsync` presents without waiting for the display, and an overlay shows
//! frame and GPU pass times.

use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::gpu::{Format, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint};
use orr::lighting::{ReferenceSettings, SceneLightingSettings, ViewLighting};
use orr::math::camera::rh::view;
use orr::math::{Affine3, DVec3, Vec2, Vec3};
use orr::output::{
    AccumulatedImage, Accumulator, Display, DisplayRequest, HookPass, Reconstruction,
    ScreenshotRequest, UiPass, ViewOutput,
};
use orr::pack::material::Material;
use orr::pack::{AssetId, Target};
use orr::scene::{
    FrameTime, GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Light, PackSource, ProducerId,
    Projection, RendererDesc, SceneDesc, TextureFilter, TransformGroupDesc,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_atmosphere::presets::solar_disc;
use orr_atmosphere::{Atmosphere, AtmosphereState};
use orr_cook::{ArchiveSpec, AssetSpec, Manifest, MeshSettings, Source};
use orr_examples::linked_ocean::{KERNELS, displacement};
use orr_examples::mesh::MeshBuilder;
use orr_examples::overlay::Overlay;
use orr_examples::perf::Perf;
use orr_examples::scene::direction;
use orr_examples::sea::water;
use orr_examples::window::Window;
use orr_examples::{
    Capture, FrameGenerationSwitch, LensSwitches, Options, Workers, assert_clean, device,
    enable_reconstruction, fixed_time, mount_at, upscale_quality,
};
use orr_ocean::{Ocean, OceanPatches, OceanQueries, OceanState, Spectrum};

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
/// Half the seabed's width, m.
const SEABED_HALF: f32 = 6000.0;
/// The first ring's cells, m, and the rings: the water reaches 4 km from the camera.
const CELL: f32 = 4.0;
const RINGS: u32 = 10;
/// What the tessellator may dice the water into.
const MAX_CLUSTERS: u32 = 16_384;
/// Where the buoy rests, m along x and z.
const BUOY_AT: Vec2 = Vec2::new(0.0, 0.0);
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

/// The camera at time `t` and what it looks at: on a circle around the buoy, or under the
/// surface beside the buoy, looking up at it across the light from `sun`.
fn camera(t: f64, still: bool, dive: bool, sun: Vec3) -> (Vec3, Vec3) {
    if dive {
        // Across the sun's azimuth, so the sun lights the scene from the side of the frame.
        let across = Vec2::new(-sun.z, sun.x).normalize() * 6.0;
        return (
            Vec3::new(BUOY_AT.x + across.x, -DIVE_DEPTH, BUOY_AT.y + across.y),
            Vec3::new(BUOY_AT.x, 0.0, BUOY_AT.y),
        );
    }
    let angle = if still { 0.0 } else { t * ORBIT_RATE };
    let eye = Vec3::new(angle.sin() as f32 * 30.0, 4.0, angle.cos() as f32 * 30.0);
    (eye, Vec3::new(BUOY_AT.x, 1.0, BUOY_AT.y))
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
            &DisplayRequest {
                vsync: !options.has("--no-vsync"),
                ..DisplayRequest::default()
            },
            desc.frames_in_flight,
        )
        .expect("display")
    });
    let upscale = upscale_quality(options);
    let mut frame_generation = display
        .as_mut()
        .map(|d| FrameGenerationSwitch::new(d, options));
    let reference = options.has("--reference");
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    if !options.headless && !reference {
        enable_reconstruction(&mut renderer);
    }
    let _workers = Workers::machine(renderer.loading());
    let (mount, mut frame) = mount_at(&mut renderer, PackSource::Memory(cook()), FIRST_FRAME);

    let to_sun = direction([
        options
            .value("--sun")
            .map_or(SUN[0], |e| e.parse().expect("--sun takes degrees")),
        SUN[1],
    ]);
    let extent = options.value("--size").map_or(HEADLESS_EXTENT, |s| {
        let (w, h) = s.split_once('x').expect("--size takes WxH");
        [w, h].map(|n| n.parse().expect("--size takes WxH"))
    });
    let atmosphere = Atmosphere::earth(DVec3::ZERO, Vec3::Y);
    let mut sky = AtmosphereState::new(gpu, &atmosphere, 0).expect("atmosphere");
    let sea = Ocean {
        spectrum: Spectrum {
            wind_speed: options
                .value("--wind")
                .map_or(11.0, |w| w.parse().expect("--wind takes m/s")),
            wind_direction: 0.6,
            depth: SEA_DEPTH,
            ..Spectrum::default()
        },
        ..Ocean::default()
    };
    let mut ocean = OceanState::new(gpu, &sea).expect("ocean");
    let rings = options
        .value("--rings")
        .map_or(RINGS, |r| r.parse().unwrap());
    let clusters = options
        .value("--clusters")
        .map_or(MAX_CLUSTERS, |r| r.parse().unwrap());
    let patches = OceanPatches::new(gpu, CELL, rings).expect("ocean patches");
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
    let f = renderer
        .begin_frame(FrameDesc {
            time: fixed_time(frame),
            scenes: &listed,
            display: None,
        })
        .expect("begin frame");
    let water = f.materials().create(&water(&ocean)).expect("water");
    let mut w = f.scene(scene).expect("scene writer");
    let group = w
        .create_transform_group(&TransformGroupDesc {
            count: 2,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: DVec3::ZERO,
        })
        .expect("transform group");
    w.transforms(group, 0, 2)
        .expect("transforms")
        .fill(Affine3::IDENTITY.into());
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
    let water_set = [water];
    if !options.has("--no-water") {
        w.set_producer(
            WATER,
            Some(&patches.desc(
                ocean.reach(),
                displacement::OCEAN,
                &water_set,
                (group, 0),
                clusters,
                clusters * 81,
            )),
        )
        .expect("water");
    }
    let sun = w
        .add_light(&Light::Directional(solar_disc(to_sun)))
        .expect("sun");
    sky.set_lights(&[sun]);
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
            "ocean target",
        )
        .expect("headless target")
    });
    let capture = options.headless || options.out.is_some();
    let still = options.headless || options.has("--still");
    let dive = options.has("--dive");
    let lens = LensSwitches::new(options).lens();
    let mut average = Accumulator::new(
        gpu,
        desc.frames_in_flight,
        ACCUMULATE_AFTER,
        AccumulatedImage::Mean,
    )
    .expect("accumulator");
    let lighting = if reference {
        ViewLighting {
            max_bounces: REFERENCE_DEPTH,
            dielectric_depth: REFERENCE_DEPTH,
            reference: Some(ReferenceSettings::default()),
            ..ViewLighting::default()
        }
    } else {
        ViewLighting::default()
    };
    let mut overlay = Overlay::new(desc.frames_in_flight);
    let mut perf = Perf::default();
    let frames = options
        .frames
        .or_else(|| options.headless.then_some(HEADLESS_FRAMES));
    let started = Instant::now();
    let mut previous = 0.0;
    let mut last: Option<(u64, TimelinePoint)> = None;
    // The buoy's placement, from the newest query that has come back.
    let mut afloat = Affine3::IDENTITY;
    for i in 0.. {
        if frames.is_some_and(|n| i >= n) {
            break;
        }
        if let Some(w) = window.as_mut() {
            if !w.pump_showing_paths(&renderer) {
                break;
            }
            for key in w.take_keys() {
                if let (Some(fg), Some(d)) = (frame_generation.as_mut(), display.as_mut()) {
                    fg.key(d, key);
                }
            }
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
        if final_frame {
            log::info!("last readout of GPU pass times:\n{}", perf.figures());
        }
        perf.add(f64::from(delta), renderer.stats());
        let (eye, target) = camera(t, still, dive, to_sun);
        let lighting = ViewLighting {
            camera_medium: dive.then_some(water),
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
        let telemetry = f.exposure_telemetry(history);
        let (extent, view_target) = match (&headless_target, f.display()) {
            (Some(t), _) => (extent, ViewTarget::Texture(t)),
            (None, Some((resolved, extent))) => {
                let text = perf.readout(
                    "ocean",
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
        if let Some(q) = queries.take(f.completed()).pop() {
            let s = q.samples[0];
            let up = Vec3::from(s.normal);
            let along = Vec3::X.cross(up).normalize();
            afloat = Affine3::from_cols(
                along.cross(up),
                up,
                along,
                Vec3::new(BUOY_AT.x, s.height, BUOY_AT.y),
            );
        }
        f.scene(scene)
            .expect("scene writer")
            .transforms(group, 1, 1)
            .expect("transforms")[0] = afloat.into();
        if i == 0 {
            sky.skip_fades();
        }
        let view = LitView {
            scene,
            history,
            position: eye.as_dvec3(),
            rotation: view::look_at_quat(eye, target, Vec3::Y).inverse(),
            projection: Projection {
                fov_y: FOV_Y,
                near: 0.05,
            },
            lens,
            camera_cut: false,
            not_rendering_scene: false,
            screenshot: (capture && final_frame)
                .then_some(ScreenshotRequest::Display { include_ui: false }),
            texture_filter: TextureFilter::Hardware,
            target: view_target,
        };
        let output = ViewOutput {
            reconstruction: Reconstruction::Upscale(upscale),
            ..ViewOutput::default()
        };
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c| {
            sky.record(c, &[]).expect("sky passes");
            // A still camera's frames average, so its sea holds still too.
            ocean
                .record(c, if still { 0.0 } else { delta })
                .expect("ocean cascades");
            patches
                .record(c, WATER, Vec2::new(eye.x, eye.z))
                .expect("ocean patches");
            queries
                .record(gpu, c, &ocean, id, &[BUOY_AT])
                .expect("ocean query");
        })
        .expect("update scenes");
        let mut average = average
            .hook(f.id(), extent, false)
            .expect("accumulate hook");
        let mut ui = |pass: &mut UiPass<'_, '_>| overlay.paint(pass, id);
        let mut hooks = ViewHooks {
            scene_referred: still.then_some(&mut average as &mut dyn FnMut(&mut HookPass<'_, '_>)),
            ui: Some(&mut ui),
            ..ViewHooks::default()
        };
        f.render_view(&view, &lighting, &output, &mut hooks)
            .expect("render view");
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
    drop(display);
    drop(queries);
    drop(patches);
    drop(ocean);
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
