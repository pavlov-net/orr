//! A mountain coast from space: New Zealand's terrain over the planet, from its open LiDAR
//! elevation and satellite imagery, and the ocean beside it over GEBCO's sea floor, under the sky
//! and its clouds. What a view needs of them is downloaded into `.tools/`.
//!
//! `--view NAME` picks a [`VIEWS`] entry, which `--eye LATITUDE,LONGITUDE,KILOMETERS`, `--target
//! LATITUDE,LONGITUDE`, `--fov DEGREES` and `--sun ELEVATION,AZIMUTH` change. `--ev EV100` sets the
//! exposure, `--texels N` asks for N normal texels across every pixel, `--extent WxH` sizes the
//! image, `--cover N` and `--seed N` change the clouds, `--clear` leaves them out, and
//! `--reference` renders without real-time approximations. In a window WASD, Q and E
//! fly, shift flies faster and dragging with the right mouse button looks around; the terrain stays
//! as fine as the first view needed, and `--still` holds that view and averages it.

use std::time::{Duration, Instant};

use orr::gpu::{
    Format, Hazards, MemoryKind, QueueKind, Stages, TextureDesc, TextureMemory, TextureRegion,
    TextureUsage, TimelinePoint, ViewDesc,
};
use orr::lighting::{MediaSettings, ReferenceSettings, SceneLightingSettings, ViewLighting};
use orr::math::{Affine3, DVec2, DVec3};
use orr::output::{
    AccumulatedImage, Accumulator, Display, DisplayRequest, Exposure, HookPass, ScreenshotRequest,
    ViewOutput,
};
use orr::scene::{
    FrameTime, GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Light, PackSource, ProducerId,
    Projection, RendererDesc, SceneDesc, TextureFilter, TransformGroupDesc,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_atmosphere::AtmosphereState;
use orr_atmosphere::presets::solar_disc;
use orr_clouds::{ClearAir, CloudState, Clouds};
use orr_examples::fly::Camera;
use orr_examples::linked_planet::{KERNELS, displacement, surface};
use orr_examples::planet::{self, Geodetic, PlanetCamera};
use orr_examples::scene::direction;
use orr_examples::sea::{self, Sea};
use orr_examples::terrain::{Detail, Heights, Terrain};
use orr_examples::window::Window;
use orr_examples::{
    Capture, LensSwitches, Options, Workers, assert_clean, device, fixed_time, gebco, linz,
    mount_at, weather,
};
use orr_ocean::{Ground, Ocean, Spectrum};
use orr_terrain::View;

const EXTENT: [u32; 2] = [1920, 1080];
const HEADLESS_FRAMES: u64 = 160;
/// The frame id the scene is created in, after the pack has mounted.
const FIRST_FRAME: u64 = 500;
/// The exposure of sunlit ground: a black sky or a dark sea in view would brighten a metered one.
const EV100: f32 = 14.4;
/// Frames a still camera renders before it starts averaging, while maps stream in.
const ACCUMULATE_AFTER: u32 = 30;
/// The scene's entry for the sea.
const WATER: ProducerId = ProducerId(0);
/// The water's depth that sets its waves' speeds, m.
const SEA_DEPTH: f32 = 2000.0;
/// The reference's bounces and dielectric vertices.
const REFERENCE_DEPTH: u32 = 64;
/// The height above which rays march the air to the surfaces they meet, m: from higher up, the
/// slices of the aerial-perspective LUT are too far apart to hold the low air, and show as rings.
const MARCH_ABOVE: f64 = 1000.0;
/// The weather, which leaves the ranges mostly clear, and how much less cloud it has than usual.
const SEED: u32 = 10;
const COVER: f32 = -0.7;
/// The camera's speed, in its heights above the sea per second.
const SPEED: f64 = 0.1;

/// Cameras, with the sun's elevation and azimuth over the anchor.
const VIEWS: [(&str, PlanetCamera, [f32; 2]); 3] = [
    ("space", planet::SPACE, planet::SUN),
    // The sun's glitter behind the land.
    (
        "glitter",
        PlanetCamera {
            eye: Geodetic::new(-45.2, 176.6, 300_000.0),
            target: Geodetic::new(-41.9, 172.6, 0.0),
            fov_y: 0.66,
        },
        [30.0, 340.0],
    ),
    // Up the ranges from over their coast.
    (
        "coast",
        PlanetCamera {
            eye: Geodetic::new(-42.95, 174.5, 40_000.0),
            target: Geodetic::new(-42.2, 173.65, 0.0),
            fov_y: 0.7,
        },
        planet::SUN,
    ),
];

fn main() {
    let options = Options::from_args();
    if let Some(c) = run(&options) {
        let path = options.out_path("earth");
        c.save_png(&path);
        log::info!("wrote {}", path.display());
    }
    assert_clean();
}

/// The numbers option `name` takes, separated by commas.
fn numbers<const N: usize>(options: &Options, name: &str) -> Option<[f64; N]> {
    let given = options.value(name)?;
    let values: Vec<f64> = given
        .split(',')
        .map(|v| v.parse().unwrap_or_else(|_| panic!("{name} takes numbers")))
        .collect();
    let count = values.len();
    Some(
        values
            .try_into()
            .unwrap_or_else(|_| panic!("{name} takes {N} numbers, not {count}")),
    )
}

/// Runs the example; headless runs and runs with `--out` return their last frame.
pub(crate) fn run(options: &Options) -> Option<Capture> {
    let gpu = device();
    let name = options.value("--view").unwrap_or("space");
    let (_, shot, sun) = VIEWS
        .iter()
        .find(|(n, ..)| *n == name)
        .unwrap_or_else(|| panic!("no view {name}"));
    let mut shot = *shot;
    if let Some([latitude, longitude, up]) = numbers(options, "--eye") {
        shot.eye = Geodetic::new(latitude, longitude, up * 1000.0);
    }
    if let Some([latitude, longitude]) = numbers(options, "--target") {
        shot.target = Geodetic::new(latitude, longitude, 0.0);
    }
    if let Some([fov]) = numbers(options, "--fov") {
        shot.fov_y = fov.to_radians() as f32;
    }
    let extent = options.extent(EXTENT);
    let texels = numbers(options, "--texels").map_or(1.0, |[n]| n);
    let terrain = Terrain::load(
        &View {
            eye: shot.position(),
            rotation: shot.rotation().as_dquat(),
            fov_y: f64::from(shot.fov_y),
            extent,
        },
        Detail {
            texels_per_pixel: texels,
            finest: 1,
        },
    );
    let d = terrain.density;
    log::info!(
        "normal texels across a pixel of land: at least {:.2}, median {:.2}, from {} pixels and \
         texels of {} to {} m",
        d.least,
        d.median,
        d.pixels,
        d.texels[1],
        d.texels[0]
    );
    log::info!("{}", linz::ATTRIBUTION);
    log::info!("{}", gebco::ATTRIBUTION);

    let mut window = (!options.headless).then(|| Window::new("orr earth", extent[0], extent[1]));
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
    let (mount, mut frame) = mount_at(&mut renderer, PackSource::Memory(terrain.pack), FIRST_FRAME);

    let sun = numbers(options, "--sun").map_or(*sun, |s| s.map(|v| v as f32));
    let ev100 = numbers(options, "--ev").map_or(EV100, |[v]| v as f32);
    let still = options.headless || options.has("--still");
    let atmosphere = planet::atmosphere();
    let mut sky = AtmosphereState::new(gpu, &atmosphere, 0).expect("atmosphere");
    let clear = ClearAir::new(gpu, &sky).expect("clear air");
    let mut clouds = (!options.has("--clear")).then(|| {
        let desc = Clouds {
            seed: numbers(options, "--seed").map_or(SEED, |[n]| n as u32),
            cover: numbers(options, "--cover").map_or(COVER, |[n]| n as f32),
            ..weather::clouds()
        };
        let mut state = CloudState::new(gpu, &sky, &desc).expect("clouds");
        state.set_exact(options.has("--reference"));
        state
    });
    let scene = renderer
        .create_scene(&SceneDesc::default(), &SceneLightingSettings::default())
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);

    frame += 1;
    let listed = [scene];
    let models: Vec<_> = terrain
        .models
        .iter()
        .map(|(model, _)| renderer.model(mount, *model).expect("tile model"))
        .collect();
    let mut f = renderer
        .begin_frame(FrameDesc {
            time: fixed_time(frame),
            scenes: &listed,
            display: None,
        })
        .expect("begin frame");
    // The ground, for the waves to shoal over.
    let ground_desc = TextureDesc::d2(
        Format::R32Float,
        Heights::SIZE,
        Heights::SIZE,
        TextureUsage::SAMPLED,
    );
    let ground = gpu
        .create_texture(&ground_desc, TextureMemory::Dedicated, "ground heights")
        .expect("ground heights");
    let mut upload = gpu
        .gpu_malloc::<f32>(
            MemoryKind::Upload,
            u64::from(Heights::SIZE).pow(2),
            "ground upload",
        )
        .expect("ground upload");
    upload
        .as_mut_slice()
        .expect("mapped memory")
        .copy_from_slice(&terrain.ground.data);
    let ground_slot = gpu.alloc_image_slot().expect("ground slot");
    let ocean = Ocean {
        ground: Some(Ground {
            heights: gpu.write_sampled(ground_slot, &ground, &ViewDesc::default()),
            center: DVec2::ZERO,
            width: Heights::WIDTH,
        }),
        spectrum: Spectrum {
            wind_speed: 8.0,
            wind_direction: 0.6,
            depth: SEA_DEPTH,
            ..Spectrum::default()
        },
        chart: sea::chart(),
        ..Ocean::default()
    };
    let ids = [displacement::OCEAN, surface::OCEAN];
    let mut sea = Sea::new(gpu, &mut f, scene, &ocean, WATER, ids).expect("sea");
    let mut w = f.scene(scene).expect("scene writer");
    let count = terrain.models.len() as u32;
    let group = w
        .create_transform_group(&TransformGroupDesc {
            count,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: DVec3::ZERO,
        })
        .expect("transform group");
    let placed = w.transforms(group, 0, count).expect("transforms");
    for (to, (_, origin)) in placed.iter_mut().zip(&terrain.models) {
        // Whole meters within 2^24 of the anchor, which f32 holds.
        *to = Affine3::from_translation(origin.as_vec3()).into();
    }
    for (first, model) in (0..).zip(models) {
        w.add_instances(&InstancesDesc {
            model,
            copies: 1,
            transforms: group,
            first,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: 4.0e6,
            animation_range: 0.0,
            user_tag: 0,
        })
        .expect("instances");
    }
    let sun = w
        .add_light(&Light::Directional(solar_disc(direction(sun))))
        .expect("sun");
    sky.set_lights(&[sun]);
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
            "earth target",
        )
        .expect("headless target")
    });
    let capture = options.headless || options.out.is_some();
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
    let mut camera = Camera::placed("shot", shot.position(), shot.rotation(), shot.fov_y);
    let frames = options
        .frames
        .or_else(|| options.headless.then_some(HEADLESS_FRAMES));
    let started = Instant::now();
    let mut previous = 0.0;
    let mut grounded = false;
    let mut last: Option<(u64, TimelinePoint)> = None;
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
        previous = t;
        if let Some(w) = window.as_mut().filter(|_| !still) {
            let speed = SPEED * planet::height(camera.position).max(100.0);
            camera.fly(w, speed as f32, delta);
        }
        let mut f = renderer
            .begin_frame(FrameDesc {
                time: FrameTime {
                    absolute: fixed_time(frame + 1).absolute + t,
                    delta,
                },
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
        let id = f.id();
        let (extent, target) = match (&headless_target, f.display()) {
            (Some(t), _) => (extent, ViewTarget::Texture(t)),
            (None, Some((_, extent))) => (extent, ViewTarget::Display),
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        let mut w = f.scene(scene).expect("scene writer");
        sea.follow(&mut w, camera.position).expect("move the water");
        drop(w);
        if i == 0 {
            sky.skip_fades();
        }
        let view = LitView {
            scene,
            history,
            position: camera.position,
            rotation: camera.rotation(),
            projection: Projection {
                fov_y: camera.fov_y,
                near: 1.0,
            },
            lens,
            camera_cut: false,
            not_rendering_scene: false,
            screenshot: (capture && final_frame)
                .then_some(ScreenshotRequest::Display { include_ui: false }),
            texture_filter: TextureFilter::Hardware,
            target,
        };
        let output = ViewOutput {
            exposure: Exposure::Manual { ev100 },
            ..ViewOutput::default()
        };
        let lighting = ViewLighting {
            media: MediaSettings {
                ap_range: if planet::height(camera.position) > MARCH_ABOVE {
                    0.0
                } else {
                    lighting.media.ap_range
                },
                ..lighting.media
            },
            ..lighting
        };
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c| {
            if !std::mem::replace(&mut grounded, true) {
                c.cmd.discard(&ground);
                c.cmd.copy_to_texture(
                    &ground,
                    &TextureRegion::whole_mip(&ground_desc, 0),
                    upload.gpu().cast(),
                );
                c.cmd
                    .barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
            }
            sky.record(c, &[]).expect("sky passes");
            if let Some(clouds) = &mut clouds {
                clouds.record(c, &atmosphere).expect("cloud passes");
            }
            // A still camera's frames average, so its sea holds still too.
            sea.record(c, if still { 0.0 } else { delta })
                .expect("ocean passes");
        })
        .expect("update scenes");
        let mut average = average.hook(id, extent, false).expect("accumulate hook");
        let mut hooks = ViewHooks {
            scene_referred: still.then_some(&mut average as &mut dyn FnMut(&mut HookPass<'_, '_>)),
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
            .wait(point, Duration::from_secs(30))
            .expect("wait");
    }
    let captured = last
        .filter(|_| capture)
        .and_then(|(id, _)| renderer.screenshots(history, id).pop())
        .map(|shot| Capture::from_screenshot(&shot));
    drop(average);
    drop(headless_target);
    drop(display);
    drop(sea);
    gpu.free_image_slot_after_submitted(ground_slot);
    drop(ground);
    drop(upload);
    if let (Some(clouds), Some((_, point))) = (clouds, last) {
        clouds.free(gpu, point);
    }
    drop(clear);
    drop(sky);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    captured
}
