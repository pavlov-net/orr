//! An open sea around an islet: `orr_terrain`'s ocean displaces rings of patches that follow the camera
//! out to the horizon, shaded by its `OceanSurface`, with a buoy riding the waves on a surface query.
//! Its ground and its ocean read one land (`ocean/land.slang`), so the waves calm where they run up
//! the beach. `--wind M_PER_S` sets the wind, `--sun DEGREES` the sun's elevation, and `--still` holds
//! the camera and the sea and averages the frames. `--height M` raises the camera, `--look
//! PITCH,AZIMUTH` turns it from the buoy to that many degrees over the horizontal and clockwise from
//! north, `--at X,Z` moves it to there from its circle around the buoy, and `--fov DEGREES` sets its
//! vertical field of view. `--dive` puts the camera under the surface, looking up at the buoy across
//! the sunlight, and `--extent WxH` sizes a headless run's image or a film's. `--record FILE` writes a
//! film instead of opening a window (`orr_examples::film` describes its flags).

use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::gpu::{
    Allocation, Format, MemoryKind, QueueKind, TextureDesc, TextureMemory, TextureUsage,
    TimelinePoint,
};
use orr::lighting::{ReferenceSettings, SceneLightingSettings, ViewLighting};
use orr::math::camera::rh::view;
use orr::math::{Affine3, DVec2, DVec3, Vec2, Vec3};
use orr::output::{
    AccumulatedImage, Accumulator, AutoExposure, DisplayRequest, Exposure, HookPass,
    ScreenshotRequest, Srgb8Image, UiPass, ViewOutput,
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
use orr_examples::film::Film;
use orr_examples::linked_ocean as linked;
use orr_examples::mesh::MeshBuilder;
use orr_examples::scene::direction;
use orr_examples::sea::Sea;
use orr_examples::window::Window;
use orr_examples::{
    Islet, LensSwitches, Options, Workers, assert_clean, device, fixed_time, mount_at,
};
use orr_terrain::ground::{
    self, Beds, FrameInput, Ground, GroundDesc, GroundSettings, Layer, Stones,
};
use orr_terrain::ocean::{self, Ocean, OceanQueries, Shore, Spectrum};

const LAYERS: &str = "layers";
const BUOY: &str = "buoy";
const WATER: ProducerId = ProducerId(0);
const GROUND: ProducerId = ProducerId(1);

const HEADLESS_EXTENT: [u32; 2] = [480, 270];
/// How long a film is without `--frames`, in s.
const FILM_SECONDS: f64 = 10.0;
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
/// The camera's speed along its circle around the buoy, radians per second.
const ORBIT_RATE: f64 = 0.03;

fn main() {
    let options = Options::from_args_or_record();
    if let Some(c) = run(&options) {
        options.save(&c, "ocean");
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
pub(crate) fn run(options: &Options) -> Option<Srgb8Image> {
    let gpu = device();
    let mut film = Film::new(options, FILM_SECONDS);
    let mut window = options
        .windowed()
        .then(|| Window::new("orr ocean", 1920, 1080));
    let desc = RendererDesc {
        kernels: &linked::KERNELS,
        ..RendererDesc::default()
    };
    let mut display = match (&window, &mut film) {
        (Some(w), _) => {
            Some(w.open_display(gpu, &DisplayRequest::default(), desc.frames_in_flight))
        }
        (None, Some(film)) => {
            Some(film.open_display(gpu, options.extent([1920, 1080]), desc.frames_in_flight))
        }
        (None, None) => None,
    };
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    let _workers = Workers::machine(renderer.loading());
    let (mount, mut frame) = mount_at(&mut renderer, PackSource::Memory(cook()), FIRST_FRAME);

    let number = |name: &str, or: f32| {
        options.value(name).map_or(or, |v| {
            v.parse()
                .unwrap_or_else(|_| panic!("{name} takes a number"))
        })
    };
    let to_sun = direction([number("--sun", SUN[0]), SUN[1]]);
    let extent = options.extent(HEADLESS_EXTENT);
    let mut sky =
        AtmosphereState::new(gpu, &Atmosphere::earth(DVec3::ZERO, Vec3::Y), 0).expect("atmosphere");
    let ocean = Ocean {
        spectrum: Spectrum {
            wind_speed: number("--wind", 9.0),
            wind_direction: 0.6,
            depth: SEA_DEPTH,
            ..Spectrum::default()
        },
        shore: Some(Shore::default()),
        ..Ocean::default()
    };
    let ocean_pipelines = ocean::Pipelines::new(&mut renderer).expect("ocean pipelines");
    let mut queries = OceanQueries::new(ocean_pipelines, 1);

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
    let layers = [
        // Sand with a few stones out of the rock, which stands in blocks.
        (
            0,
            2.0,
            Some(Stones {
                of: 1,
                size: 0.6,
                share: 0.04,
            }),
            None,
        ),
        (1, 4.0, None, Some(Beds::default())),
    ]
    .map(|(i, size, stones, beds)| {
        let id = AssetId::from_name(&format!("{LAYERS}/material/{i}"));
        let material = renderer.material(mount, id).expect("a layer's material");
        Layer {
            stones,
            beds,
            ..Layer::new(material, size)
        }
    });
    let pipelines = ground::Pipelines::new(&mut renderer).expect("ground pipelines");
    let mut ground = Ground::new(
        &renderer,
        &GroundDesc {
            scene,
            producer: GROUND,
            pipelines,
            surface: linked::surface::GROUND,
            displacement: linked::displacement::GROUND,
            settings: GroundSettings::default(),
            frames_in_flight: desc.frames_in_flight,
        },
        &layers,
    )
    .expect("ground");
    let blocks = u64::from(desc.frames_in_flight) + 1;
    // The land for each frame's ground and ocean, which share the ground's origin.
    let mut lands: Allocation<[i32; 4]> = gpu
        .gpu_malloc(MemoryKind::Upload, blocks, "land")
        .expect("land");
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
    let ids = [linked::displacement::OCEAN, linked::surface::OCEAN];
    let mut sea = Sea::new(gpu, ocean_pipelines, &mut f, scene, &ocean, WATER, ids).expect("sea");
    let mut w = f.scene(scene).expect("scene writer");
    let group = w
        .create_transform_group(&TransformGroupDesc {
            count: 1,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: DVec3::ZERO,
        })
        .expect("transform group");
    let resting = Affine3::IDENTITY;
    w.transforms(group, 0, 1)
        .expect("transforms")
        .fill(resting.into());
    w.add_instances(&InstancesDesc {
        model: buoy,
        copies: 1,
        transforms: group,
        first: 0,
        pose: None,
        material_set: None,
        flags: InstanceFlags::RASTER | InstanceFlags::RAY,
        rt_range: 20_000.0,
        animation_range: 0.0,
        user_tag: 0,
    })
    .expect("instances");
    let sun = w
        .add_light(&Light::Directional(solar_disc(to_sun)))
        .expect("sun");
    sky.set_lights(&[sun]);
    w.set_environment(sky.data());
    w.set_medium(sky.data());
    sea.follow(&mut w, DVec3::ZERO).expect("move the water");
    drop(w);
    let id = f.id();
    let mut land = |id: u64, origin: DVec3| {
        let at = id % blocks;
        let o = origin.as_ivec3();
        lands.as_mut_slice().expect("mapped")[at as usize] = [o.x, o.y, o.z, 0];
        lands.gpu().offset(at).cast::<Islet>()
    };
    sea.ocean.land(DVec3::ZERO, land(id, DVec3::ZERO));
    f.update_scenes(&mut |c| {
        sea.record(c, 0.0).expect("ocean passes");
        queries
            .record(gpu, c, &sea.ocean, id, &[DVec2::ZERO])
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
    let still = options.headless || options.has("--still");
    let dive = options.has("--dive");
    let height = number("--height", 4.0);
    let at = options.value("--at").map(|v| {
        let (x, z) = v.split_once(',').expect("--at takes X,Z");
        [x, z].map(|m| m.parse::<f32>().expect("--at takes meters"))
    });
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
    let frames = options.frame_count(film.as_ref(), HEADLESS_FRAMES);
    let started = Instant::now();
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
        let t = options.clock(film.as_ref(), i, started);
        let delta = (t - previous) as f32;
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + t,
            delta,
        };
        previous = t;
        let (mut position, target) = camera(if still { 0.0 } else { t }, height, dive, to_sun);
        if let Some([x, z]) = at {
            (position.x, position.z) = (x, z);
        }
        let toward = look.unwrap_or(target - position);
        let position = position.as_dvec3();
        let lighting = ViewLighting {
            camera_medium: dive.then_some(sea.water),
            ..lighting
        };

        if let Some(film) = &mut film {
            film.update(&renderer);
        }
        let mut f = renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
        if let Some(film) = &mut film {
            film.begin(&mut f);
        }
        let id = f.id();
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
            afloat = Affine3::from_cols(along.cross(up), up, along, s.height * Vec3::Y);
        }
        let mut w = f.scene(scene).expect("scene writer");
        w.transforms(group, 0, 1).expect("transforms")[0] = afloat.into();
        sea.follow(&mut w, position).expect("move the water");
        drop(w);
        let origin = ground.origin(position);
        let land = land(id, origin);
        sea.ocean.land(origin, land);
        let input = FrameInput {
            frame: id,
            eye: position,
            land,
            grass: None,
        };
        ground
            .write(
                &mut f.materials(),
                &mut f.scene(scene).expect("scene writer"),
                &input,
            )
            .expect("write the ground");
        if i == 0 {
            sky.skip_fades();
        }
        let view = LitView {
            scene,
            history,
            position,
            rotation: view::look_at_quat(Vec3::ZERO, toward, Vec3::Y).inverse(),
            projection: Projection { fov_y, near: 0.05 },
            lens,
            camera_cut: false,
            not_rendering_scene: false,
            screenshot: (capture && final_frame)
                .then_some(ScreenshotRequest::Display { include_ui: false }),
            texture_filter: TextureFilter::Hardware,
            target: view_target,
        };
        // Metered over the brighter half of the view, which the sun's glitter doesn't darken.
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
                .record(gpu, c, &sea.ocean, id, &[DVec2::ZERO])
                .expect("ocean query");
            ground.record(c).expect("ground kernels");
        })
        .expect("update scenes");
        let mut average = average
            .hook(f.id(), extent, false)
            .expect("accumulate hook");
        let mut ui = |pass: &mut UiPass<'_, '_>| {
            if let Some(film) = &mut film {
                film.paint(pass, id);
            }
        };
        let mut hooks = ViewHooks {
            ui: Some(&mut ui),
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
            .wait(point, Duration::from_secs(10))
            .expect("wait");
    }
    if let Some(film) = film {
        film.finish(&mut renderer, display.take().expect("the film's display"));
    }
    let captured = last
        .filter(|_| capture)
        .and_then(|(id, _)| renderer.screenshots(history, id).pop())
        .map(|shot| shot.srgb8());
    drop(average);
    drop(headless_target);
    drop(display);
    drop(queries);
    drop(sea);
    drop(ground);
    drop(lands);
    drop(sky);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    captured
}

/// The buoy, whose origin is its waterline, and a small mesh of the materials of the ground's layers,
/// cooked into an in-memory pack.
fn cook() -> Arc<[u8]> {
    let sand = Material {
        base_color: orr_examples::rec2020([0.62, 0.54, 0.4]).to_array(),
        specular_roughness: 0.9,
        ..Material::default()
    };
    let rock = Material {
        base_color: orr_examples::rec2020([0.2, 0.19, 0.18]).to_array(),
        specular_roughness: 0.85,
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

    let mut layers = MeshBuilder::default();
    for (section, x) in [(0, 0.0), (1, 1.0)] {
        let corner = |x: f32, z: f32| Vec3::new(x, 0.0, z);
        let corners = [
            corner(x, 1.0),
            corner(x + 1.0, 1.0),
            corner(x + 1.0, 0.0),
            corner(x, 0.0),
        ];
        layers.quad(section, corners, 1);
    }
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
                model(LAYERS, layers, vec![sand, rock]),
                model(BUOY, float, vec![paint, steel]),
            ],
        )],
    };
    orr_cook::cook(&manifest, &Default::default())
        .expect("cook")
        .memory
        .remove(0)
}
