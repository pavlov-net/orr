//! A viewer for scenes orr cooks: a USD stage or a glTF file, `SCENE`, cooked at startup, or a pack
//! `orr_cook` wrote, mounted as it is, under `orr_atmosphere`'s sky in clean air, linked into orr's
//! kernels as their environment and medium, whose suns are the scene's distant lights; a USD
//! stage's dome lights add their own light, and a scene with no lights at all, emissive surfaces
//! aside, gets a sun. A USD stage's Catmull-Clark meshes cook as subdivision cages, and its curves
//! as strands. It renders in real time through one of the scene's cameras, with its lens's depth of
//! field where it has a film back, and denoises with ray reconstruction at the output's size where
//! the platform has it. `--reference` renders the accumulation reference instead, through the same
//! lens, and averages its frames in a scene-referred hook. A stage to view is
//! `examples/usd/glass_bar.usda`, a bar with many glasses, whose `doc` names its cameras.
//!
//! `scene-viewer SCENE [--asset NAME] [--camera NAME] [--subdivision HOW] [--width W] [--fog
//! DENSITY,FALLOFF] [--reference] [--photons N] [--ev100 EV] [--speed M/S] [--frame-generation]
//! [--sun ELEVATION,AZIMUTH] [--sun-radius DEGREES] [--view x,y,z,yaw,pitch,fov] [--grade FILE]
//! [--local-exposure STRENGTH] [--frames N] [--headless] [--out file.png] [--shots FILE]
//! [--record FILE [--path FILE]]
//! [--reconstruction off|native|upscale|quality|balanced|performance|ultra-performance]`: `.usd`, `.usda`, `.usdc` and `.usdz`
//! files cook as USD, `.gltf` and `.glb` as glTF, and an `.orr` file is a pack, of which `--asset`
//! names the scene to view where it holds several. The camera is the scene's camera `NAME`, by its
//! name or the end of its USD prim path, or its only one; a scene with no camera is seen from one
//! that frames what it places. `--subdivision` cooks a stage's Catmull-Clark meshes as a `cage`,
//! unless told otherwise, as `refined` triangles on the same surface, or as their `hull`, the
//! control faces. The image is `W` pixels wide, 1920 unless told otherwise, and as tall as the
//! camera's aspect makes it, 16:9 where the camera leaves it to the output. `--fog` adds height fog
//! whose extinction at the ground is `DENSITY` per meter, falling by e over `FALLOFF` m.
//! `--reconstruction off` shows real time's own frames, without ray reconstruction, and its other
//! values have it upscale from a smaller size. `--photons` sets
//! the reference's caustic photons each frame, 0 leaving caustics to BSDF rays. `--ev100` fixes the
//! exposure, which is automatic without it. Headless runs render [`HEADLESS_FRAMES`] frames, or
//! [`REFERENCE_FRAMES`] with `--reference`, unless told otherwise, and write the last as a PNG; a
//! windowed run needs `--frames` to write one, panel included. `--shots` renders several images
//! headless from one cook: each line of `FILE` is `OUT [--sun ELEVATION,AZIMUTH] [--fog
//! DENSITY,FALLOFF]`, which turns the first sun to the light at `ELEVATION` and `AZIMUTH` degrees
//! (the azimuth from -Z toward +X), or keeps the scene's, and sets the height fog, or `--fog`'s,
//! then renders the frames afresh and writes the last to `OUT`, a path from `FILE`'s folder. The
//! log gives the time per frame once exposure has settled.
//!
//! `--record` writes a film instead of opening a window (`orr_examples::film` describes its flags):
//! once around what the scene places, still through the camera `--camera` names, or along the path in
//! `--path`'s file (`orr_examples::path`).
//!
//! In a windowed run WASD moves, Q and E sink and rise, shift moves faster and dragging with the
//! right mouse button looks around, at [`WALK_SPEED`] until `--speed` or the panel says otherwise. L logs
//! the view, as a line of a path's file takes it after the time, and appends it to `scene-viewer-views.txt` beside the executable. On
//! macOS a left click also locks the pointer to look around until Escape, and hides the panel
//! meanwhile.
//! `--frame-generation` adds one interpolated image between rendered frames. F toggles it.
//! `--sun` sets the first sun's angles in degrees, as in a shot.
//! `--sun-radius` changes that sun's angular radius in degrees at constant illuminance.
//! `--view` overrides the starting pose and vertical field of view in degrees.
//! `--grade` loads a live color grade and GT7 settings. C toggles the grade.
//! `--local-exposure` compresses large-scale brightness differences in stops per stop.
//! A panel over the view, starting where the flags put it, changes while the view runs: the
//! atmosphere's aerosol, air, ground and height fog; the sky's suns, where the scene's own distant
//! lights can be turned and dimmed and others added and removed; the exposure; how fast the keys
//! move; and whether the view renders in real time, with or without ray reconstruction, or as the
//! reference, whose mean starts over at every change.
//!
//! The viewer places the cage and the groom of the model a stage's partitions cook into, as no
//! partition does. A stage with Catmull-Clark meshes in other models, such as instancer prototypes
//! and rigs, cooks them all as polygons instead, with a warning. The grooms of other models, posed
//! pages and posed models, such as skinned meshes and rigs, are left out, with a warning, and the
//! sky takes at most [`MAX_SKY_LIGHTS`] suns.
//!
//! A pack can supply authored mesh levels and directional impostors in a companion layout.
//! See [`orr_examples::lod`] for the placement and screen-size rules.

use std::collections::HashSet;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::gpu::{Format, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint};
use orr::lighting::{ReferenceSettings, SceneLightingSettings, ThinLens, ViewLighting};
use orr::math::camera::rh::view;
use orr::math::{Affine3, BVec3, DVec3, IVec3, Vec3};
use orr::output::{
    AccumulatedImage, Accumulator, DisplayRequest, Exposure, ExposureTelemetry, HookPass,
    LocalExposure, Reconstruction, ScreenshotRequest, ViewOutput,
};
use orr::pack::instance::{self, InstancePageInfo};
use orr::pack::layout::{CameraFrame, CameraSource, LayoutInfo};
use orr::pack::model::ModelInfo;
use orr::pack::splats::SplatsHeader;
use orr::pack::{Aabb, Archive, AssetId, Class, Target, names};
use orr::scene::{
    DepthOfField, DirectionalLight, Focus, FrameStats, FrameTime, GroomDesc, GroupKind,
    GroupWriter, InstanceFlags, Layout, Lens, Light, LightId, PackSource, PartitionRef, ProducerId,
    Projection, RendererDesc, SceneDesc, SubdDesc, TextureFilter, TransformGroupDesc, tessellation,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_atmosphere::{
    Aerosol, Atmosphere, AtmosphereState, HeightFog, MAX_FOLDED_LIGHTS, MAX_SKY_LIGHTS,
};
use orr_cook::{ArchiveSpec, AssetSpec, GltfSettings, Manifest, Source, Subdivision, UsdSettings};
use orr_examples::fly::{Camera, note_view};
use orr_examples::grade::GradeFile;
use orr_examples::linked::KERNELS;
use orr_examples::lod::Lods;
use orr_examples::overlay::Overlay;
use orr_examples::path::CameraPath;
use orr_examples::perf::Perf;
use orr_examples::scene::{FOV_Y, angles, direction, sun};
use orr_examples::window::{KeyCode, Window};
use orr_examples::{
    FrameGenerationSwitch, Options, assert_clean, device, enable_reconstruction, entries,
    entry_head, fixed_time, mount_at, read_blob, save,
};

const HEADLESS_FRAMES: u64 = 240;
const REFERENCE_FRAMES: u64 = 1024;
const WIDTH: u32 = 1920;
const SUN_RADIUS_DEGREES: RangeInclusive<f32> = 0.01..=20.0;
/// The output's width over height where the camera leaves it to the output.
const ASPECT: f32 = 16.0 / 9.0;
/// The name of the asset a scene cooked at startup cooks to.
const ASSET: &str = "scene";
/// The direction from a scene without a camera to the camera that frames it: in front, to the
/// right and above.
const FRAMING_VIEW: Vec3 = Vec3::new(0.5, 0.35, 1.0);
/// How fast the keys move without `--speed`, in m/s.
const WALK_SPEED: f32 = 2.0;
/// The frame id the scene is created after, so that headless runs repeat.
const FIRST_FRAME: u64 = 8;
/// The reference's bounces and dielectric vertices.
const REFERENCE_DEPTH: u32 = 64;
/// Frames before the reference's mean starts and frames are timed, while auto exposure settles.
const SETTLE_FRAMES: u32 = 30;
/// The real-time depth of field's largest circle of confusion, as a share of the output height.
const MAX_COC: f32 = 0.04;
/// The clusters the tessellator may dice a stage's subdivision cages into for each 1920 by 960
/// pixels of output; the dicing rate follows the output's pixels.
const CAGE_CLUSTERS: u32 = 16_384;
/// Height fog's albedo and droplets, under `--fog`'s density and falloff or the panel's.
const FOG: HeightFog = HeightFog {
    density: 0.003,
    falloff_height: 3.0,
    base_height: 0.0,
    albedo: Vec3::splat(0.95),
    droplet_diameter: 10.0,
};

fn main() {
    let options = Options::from_args_or_record();
    let scene_path = scene_path(&options);
    let width: u32 = options
        .value("--width")
        .map_or(WIDTH, |w| w.parse().expect("--width takes a pixel count"));
    let fog = options.value("--fog").map(parse_fog);
    let local_exposure = options
        .value("--local-exposure")
        .map(|strength| LocalExposure {
            strength: strength.parse().expect("--local-exposure takes a number"),
        });
    let shots = options.value("--shots").map(|path| {
        assert!(options.headless, "--shots renders headless");
        read_shots(Path::new(path))
    });
    let reference = options.has("--reference");
    let exposure = options
        .value("--ev100")
        .map_or_else(Exposure::default, |e| Exposure::Manual {
            ev100: e.parse().expect("--ev100 takes a number"),
        });

    let speed: f32 = options.value("--speed").map_or(WALK_SPEED, |s| {
        s.parse().expect("--speed takes a number of m/s")
    });

    let gpu = device();
    let mut grade = options
        .value("--grade")
        .map(|path| GradeFile::new(Path::new(path), Default::default()));
    let Pack {
        source,
        archive,
        asset,
        cage,
        groom,
    } = Pack::of(&scene_path, &options);
    let mut desc = RendererDesc {
        kernels: &KERNELS,
        ..RendererDesc::default()
    };
    if let Some(page) = entries(&archive, Class::InstancePage).next() {
        let page = InstancePageInfo::parse(&read_blob(&archive, page, 0));
        desc.cell_log2 = page.expect("an instance page").header.cell_log2;
    }
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    // A windowed run can switch to real time and ray reconstruction later.
    let asked = options.value("--reconstruction");
    let wants_reconstruction = !reference && asked != Some("off");
    // What the panel turns on, too.
    let reconstruct = match asked {
        None | Some("off") => Reconstruction::Dlaa,
        Some(_) => options.reconstruction(),
    };
    let reconstruction_available =
        (wants_reconstruction || !options.headless) && enable_reconstruction(&mut renderer);
    let reconstruction = reconstruction_available && wants_reconstruction;
    log::info!(
        "ray reconstruction {}",
        if reconstruction { "on" } else { "off" }
    );
    let _workers = orr_examples::Workers::machine(renderer.loading());
    let (mount, mut frame) = mount_at(&mut renderer, source, FIRST_FRAME);
    let layout = renderer
        .layout(mount, AssetId::from_name(&names::layout(&asset)))
        .expect("the scene's layout");
    let own_model = (cage || groom).then(|| {
        renderer
            .model(
                mount,
                AssetId::from_name(&names::ModelName::WHOLE.entry(&asset)),
            )
            .expect("the stage's model")
    });
    let posed = |model| {
        let skeleton = renderer.model_skeleton(model);
        skeleton.expect("the stage's model").is_some()
    };
    let strands = match own_model {
        Some(model) if groom && !posed(model) => {
            let sections = renderer.groom_sections(model).expect("the stage's groom");
            sections.len() as u32
        }
        _ => 0,
    };
    let named = options.value("--camera");
    let path = CameraPath::from_options(&options);
    let orbits = options.record.is_some() && path.is_none() && named.is_none();
    let picked = (!orbits).then(|| pick_camera(&layout, named)).flatten();
    let (camera, path) = match picked {
        Some(camera) => (camera, path),
        None => {
            let (camera, center) = framing_camera(&archive, &asset);
            let orbit = || CameraPath::orbit(center, camera.position, camera.frame.fov_y());
            let path = path.or_else(|| orbits.then(orbit));
            (camera, path)
        }
    };
    let mut lods = Lods::read(&archive, &asset, &renderer, mount);
    // Its index holds every mount blob.
    drop(archive);
    log::info!("camera {}", camera.name);
    let aspect = camera.frame.aspect().unwrap_or(ASPECT);
    let extent = [width, (width as f32 / aspect).round() as u32];
    let cage_clusters = CAGE_CLUSTERS * (extent[0] * extent[1]).div_ceil(1920 * 960);
    // The camera's lens: a thin lens for the reference, and depth of field over the real-time
    // image.
    let (thin_lens, lens) = match camera.frame {
        CameraFrame::Film {
            focal_length,
            aperture,
            f_stop,
            focus_distance,
        } => {
            let thin_lens = (f_stop > 0.0).then_some(ThinLens {
                aperture_radius: focal_length / (2.0 * f_stop),
                focus_distance,
            });
            let lens = Lens {
                sensor_height_mm: aperture[1] * 1000.0,
                shutter: 0.0,
                depth_of_field: (f_stop > 0.0).then_some(DepthOfField {
                    f_number: f_stop,
                    focus: Focus::Manual {
                        distance_m: focus_distance,
                    },
                    blades: 0,
                    round_at_f_number: 0.0,
                    max_coc: MAX_COC,
                }),
                ..Lens::default()
            };
            (thin_lens, lens)
        }
        CameraFrame::Fov { .. } => (
            None,
            Lens {
                shutter: 0.0,
                ..Lens::default()
            },
        ),
    };

    let mut window = (!options.headless)
        .then(|| Window::for_run_along(&options, "orr scene-viewer", extent, path).lock_on_click());
    let mut panel = window.as_mut().filter(|w| !w.is_film()).map(|w| {
        let overlay = Overlay::new(desc.frames_in_flight);
        w.attach_egui(overlay.context());
        Panel {
            overlay,
            fog: fog.unwrap_or(FOG),
            ev100: match &exposure {
                Exposure::Manual { ev100 } => *ev100,
                Exposure::Auto(auto) => auto.reference_ev100,
            },
            reconstruction_available,
            speed,
            perf: Perf::default(),
            shown: None,
            telemetry: None,
        }
    });
    let mut display = window
        .as_ref()
        .map(|w| w.open_display(gpu, &DisplayRequest::default(), desc.frames_in_flight));
    let mut frame_generation = FrameGenerationSwitch::new(display.as_mut(), &options);
    let scene = renderer
        .create_scene(&SceneDesc::default(), &SceneLightingSettings::default())
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);
    let atmosphere = Atmosphere {
        // Clean air, so the sky away from the sun stays blue at dusk.
        aerosol: Aerosol::clean_continental(),
        height_fog: fog,
        ..Atmosphere::earth(DVec3::ZERO, Vec3::Y)
    };
    let mut sky = AtmosphereState::new(gpu, &atmosphere, 0).expect("atmosphere");
    // The suns are in the sky from the first frame that records it.
    sky.skip_fades();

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
    let mut suns = Vec::new();
    for (partition, p) in layout.partitions.iter().enumerate() {
        let id = w
            .add_partition(&PartitionRef {
                layout: &layout,
                partition,
                flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                rt_range: f32::INFINITY,
                animation_range: 0.0,
                user_tag: 0,
                splat_nits: 200.0,
            })
            .expect("partition");
        let ids = w.partition_lights(id).expect("the partition's lights");
        suns.extend(
            p.lights
                .iter()
                .zip(ids)
                .filter_map(|(l, id)| match l.light {
                    Light::Directional(light) => Some(Sun {
                        id: Some(id),
                        scene: true,
                        light,
                    }),
                    _ => None,
                }),
        );
        if !p.posed_pages.is_empty() || !p.posed.is_empty() {
            log::warn!(
                "partition {partition}: {} posed pages and {} posed models, such as skinned \
                 meshes and rigs, are left out",
                p.posed_pages.len(),
                p.posed.len()
            );
        }
    }
    if layout
        .partitions
        .iter()
        .all(|p| p.lights.is_empty() && p.domes.is_empty())
    {
        log::info!("the scene has no lights, emissive surfaces aside, so the sky has a sun");
        let light = sun();
        suns.push(Sun {
            id: Some(w.add_light(&Light::Directional(light)).expect("sun")),
            scene: false,
            light,
        });
    }
    if suns.len() > MAX_SKY_LIGHTS {
        log::warn!(
            "the sky takes {MAX_SKY_LIGHTS} of the scene's {} distant lights as suns",
            suns.len()
        );
        suns.truncate(MAX_SKY_LIGHTS);
    }
    if let Some(model) = own_model {
        let group = w
            .create_transform_group(&TransformGroupDesc {
                count: 1,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: DVec3::ZERO,
            })
            .expect("the stage's transform");
        w.transforms(group, 0, 1).expect("the stage's transform")[0] = Affine3::IDENTITY.into();
        if cage {
            w.set_subd(
                ProducerId(0),
                Some(&SubdDesc {
                    model,
                    transform: (group, 0),
                    max_clusters: cage_clusters,
                    max_vertices: cage_clusters * tessellation::MAX_VERTICES,
                    ..SubdDesc::default()
                }),
            )
            .expect("the stage's cage");
        }
        for section in 0..strands {
            w.set_groom(
                ProducerId(1 + section),
                Some(&GroomDesc {
                    model,
                    section,
                    transform: (group, 0),
                    ..GroomDesc::default()
                }),
            )
            .expect("the stage's groom");
        }
    }
    sky.set_lights(&sun_ids(&suns));
    w.set_environment(sky.data());
    w.set_medium(sky.data());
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
            "scene-viewer target",
        )
        .expect("headless target")
    });
    let mut average = Accumulator::new(
        gpu,
        desc.frames_in_flight,
        SETTLE_FRAMES,
        AccumulatedImage::Mean,
    )
    .expect("accumulator");
    let reference_lighting = ViewLighting {
        max_bounces: REFERENCE_DEPTH,
        dielectric_depth: REFERENCE_DEPTH,
        reference: Some(ReferenceSettings {
            lens: thin_lens,
            photons: options.value("--photons").map_or_else(
                || ReferenceSettings::default().photons,
                |n| n.parse().expect("--photons takes a count"),
            ),
            ..ReferenceSettings::default()
        }),
        ..ViewLighting::default()
    };
    let mut settings = Settings {
        atmosphere,
        suns,
        exposure,
        reconstruction,
        reference,
    };
    let mut applied = settings.clone();
    if let Some(angles) = options.value("--sun") {
        let sun = settings.suns.first_mut().expect("--sun needs a sun");
        sun.light.direction_to_light =
            direction(parse_floats(angles, "--sun takes ELEVATION,AZIMUTH"));
    }
    if let Some(radius) = options.value("--sun-radius") {
        let degrees: f32 = radius.parse().expect("--sun-radius takes degrees");
        assert!(
            SUN_RADIUS_DEGREES.contains(&degrees),
            "--sun-radius takes degrees in {SUN_RADIUS_DEGREES:?}"
        );
        let sun = settings.suns.first_mut().expect("--sun-radius needs a sun");
        sun.light.angular_radius = degrees.to_radians();
    }
    let frames = options.frames.or_else(|| {
        options.headless.then_some(if reference {
            REFERENCE_FRAMES
        } else {
            HEADLESS_FRAMES
        })
    });
    let capture = options.headless || options.out.is_some();
    // A headless run without `--shots` is one shot, as the flags have it.
    let shots = shots.unwrap_or_else(|| {
        vec![Shot {
            out: options.out_path("scene-viewer"),
            sun: None,
            fog: None,
        }]
    });
    let per_shot = frames;
    let frames = frames.map(|n| n * shots.len() as u64);
    let first_sun = settings.suns.first().map(|s| s.light.direction_to_light);
    assert!(
        first_sun.is_some() || shots.iter().all(|s| s.sun.is_none()),
        "--sun turns the scene's first sun"
    );
    let mut eye = options.value("--view").map_or_else(
        || {
            Camera::placed(
                "eye",
                camera.position,
                camera.rotation,
                camera.frame.fov_y(),
            )
        },
        Camera::parse,
    );
    let opening = fixed_time(frame + 1);
    let mut time = opening;
    let mut last: Option<(u64, TimelinePoint)> = None;
    // When the frames after the first `SETTLE_FRAMES` started, to time them.
    let mut timed = None;
    let mut rendered = 0;
    let mut last_output = None;
    for i in 0.. {
        if frames.is_some_and(|n| i >= n) {
            break;
        }
        if i == u64::from(SETTLE_FRAMES) {
            timed = Some((i, Instant::now()));
        }
        if settings.reference && i % 64 == 0 {
            log::info!("{} frames in the mean", average.frames());
        }
        if let Some(w) = window.as_mut()
            && !w.pump_showing_paths(&renderer)
        {
            break;
        }
        if let (Some(w), Some(p), Some(d)) = (window.as_mut(), panel.as_mut(), display.as_mut()) {
            for key in w.take_keys() {
                frame_generation.press(d, key);
                if key == KeyCode::KeyL {
                    note_view("scene-viewer", &eye);
                }
                if let Some(g) = &mut grade {
                    g.key(key);
                }
            }
            if let Some(g) = &mut grade {
                g.poll();
            }
            let dt = p.count_frame(renderer.stats());
            if i > 0 {
                time.delta = dt;
                time.absolute += f64::from(dt);
            }
            let mean_frames = average.frames();
            let locked = w.pointer_locked();
            w.run_egui(|input| {
                if locked {
                    p.overlay.run(input, |_| {})
                } else {
                    p.show(input, &mut settings, mean_frames, grade.as_ref())
                }
            });
            let was = eye;
            eye.fly(w, p.speed, dt);
            if settings.reference && eye != was {
                average.restart(SETTLE_FRAMES);
            }
        }
        if let Some(film) = window.as_ref().and_then(Window::film_camera) {
            eye = film;
        }
        let final_frame = frames.is_some_and(|n| i + 1 == n);
        // Headless, the shot this frame renders and whether it starts or ends it.
        let shot = per_shot
            .filter(|_| options.headless)
            .map(|n| ((i / n) as usize, i % n == 0, (i + 1) % n == 0));
        if let Some((k, true, _)) = shot {
            let s = &shots[k];
            settings.atmosphere.height_fog = s.fog.or(fog);
            if let (Some(sun), Some(to_light)) = (settings.suns.first_mut(), first_sun) {
                sun.light.direction_to_light = s.sun.map_or(to_light, direction);
            }
            // A jump in the time of day, where the sky's fades would show the last shot's lights.
            sky.skip_fades();
        }
        rendered = i + 1;
        if panel.is_none() {
            time = FrameTime {
                absolute: opening.absolute + options.fixed_seconds(i),
                delta: options.fixed_seconds(1) as f32,
            };
        }
        let mut f = renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
        let id = f.id();
        if let Some(p) = panel.as_mut() {
            p.telemetry = f.exposure_telemetry(history);
        }
        // Ray reconstruction's history and the exposure start over with each shot after the first.
        let mut camera_cut = matches!(shot, Some((k, true, _)) if k > 0);
        if settings != applied {
            if settings.atmosphere != applied.atmosphere {
                sky.set(&settings.atmosphere);
            }
            if settings.suns != applied.suns {
                let mut w = f.scene(scene).expect("scene writer");
                for old in &applied.suns {
                    if !settings.suns.iter().any(|s| s.id == old.id) {
                        w.remove_light(old.id.expect("an applied sun's id"))
                            .expect("remove a sun");
                    }
                }
                for sun in &mut settings.suns {
                    let light = Light::Directional(sun.light);
                    match sun.id {
                        None => sun.id = Some(w.add_light(&light).expect("add a sun")),
                        Some(id) => w.set_light(id, &light).expect("set a sun"),
                    }
                }
                sky.set_lights(&sun_ids(&settings.suns));
            }
            // Ray reconstruction's history and the exposure start over with the mode.
            camera_cut |= settings.reference != applied.reference;
            if settings.reference {
                average.restart(SETTLE_FRAMES);
            }
            applied = settings.clone();
        }
        let reconstruction = settings.reconstruction && !settings.reference;
        let lighting = if settings.reference {
            reference_lighting
        } else {
            ViewLighting::default()
        };
        let output = ViewOutput {
            exposure: settings.exposure.clone(),
            grade: grade.as_ref().map_or_default(GradeFile::grade),
            gt7: grade.as_ref().map_or_default(GradeFile::tonemap),
            local_exposure,
            reconstruction: if reconstruction {
                reconstruct
            } else {
                Reconstruction::Off
            },
            ..ViewOutput::default()
        };
        let (view_extent, target) = match (&headless_target, f.display()) {
            (Some(t), _) => (extent, ViewTarget::Texture(t)),
            (None, Some((_, extent))) => (extent, ViewTarget::Display),
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        if let Some(lods) = &mut lods {
            lods.update(
                &mut f.scene(scene).expect("scene writer"),
                eye.position,
                view_extent[1],
                eye.fov_y,
            );
        }
        let view = LitView {
            scene,
            history,
            position: eye.position,
            rotation: eye.rotation(),
            projection: Projection {
                fov_y: eye.fov_y,
                near: camera.near,
            },
            lens,
            camera_cut,
            not_rendering_scene: false,
            screenshot: (capture && shot.map_or(final_frame, |(_, _, end)| end)).then_some(
                ScreenshotRequest::Display {
                    include_ui: !options.headless,
                },
            ),
            texture_filter: TextureFilter::Hardware,
            target,
        };
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c| sky.record(c, &[]).expect("sky passes"))
            .expect("update scenes");
        let mut average = average
            .hook(id, view_extent, false)
            .expect("accumulate hook");
        let mut ui = |pass: &mut orr::output::UiPass<'_, '_>| {
            if let Some(p) = panel.as_mut() {
                p.overlay.paint(pass, id);
            }
        };
        let mut hooks = ViewHooks {
            scene_referred: settings
                .reference
                .then_some(&mut average as &mut dyn FnMut(&mut HookPass<'_, '_>)),
            ui: Some(&mut ui),
            ..ViewHooks::default()
        };
        let result = f
            .render_view(&view, &lighting, &output, &mut hooks)
            .expect("render view");
        let point = f.end().expect("end frame");
        if !result.compiling
            && let (Some(w), Some(d)) = (&mut window, &display)
            && let Some(shown) = d.last_presented().filter(|s| s.present_id.is_some())
        {
            let state = (
                result.render_extent,
                view_extent,
                result.reconstruction,
                shown.generated,
            );
            if last_output != Some(state) {
                let [rw, rh] = result.render_extent;
                let [ow, oh] = view_extent;
                let generated = shown.generated;
                log::info!(
                    "reconstruction {:?}, {rw}x{rh} to {ow}x{oh}, {generated} generated per frame",
                    result.reconstruction
                );
                let fg = if generated > 0 { "on" } else { "off" };
                w.set_title(&format!(
                    "orr scene-viewer  ·  {rw}×{rh} → {ow}×{oh}  ·  Frame generation {fg} (F)"
                ));
                last_output = Some(state);
            }
        }
        last = Some((id, point));
        if let Some((k, _, true)) = shot {
            gpu.queue(QueueKind::Render)
                .expect("render queue")
                .wait(point, Duration::from_secs(30))
                .expect("wait");
            let image = renderer
                .screenshots(history, id)
                .pop()
                .expect("the shot's screenshot");
            save(&shots[k].out, |path| image.save(path));
        }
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
    if let Some((first, started)) = timed.filter(|&(first, _)| rendered > first) {
        let frames = rendered - first;
        log::info!(
            "{:.1} ms per frame over the last {frames} frames",
            started.elapsed().as_secs_f64() * 1000.0 / frames as f64
        );
    }
    let captured = last
        .filter(|_| capture && !options.headless)
        .and_then(|(id, _)| renderer.screenshots(history, id).pop());
    if let Some(c) = captured {
        options.save("scene-viewer", |path| c.save(path));
    }
    drop(panel);
    drop(average);
    drop(headless_target);
    drop(sky);
    drop(display);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    assert_clean();
}

/// The pack the view mounts.
struct Pack {
    source: PackSource,
    archive: Archive,
    /// The scene's name in the pack.
    asset: String,
    /// It holds the cage the viewer places.
    cage: bool,
    /// It holds the groom the viewer places.
    groom: bool,
}

impl Pack {
    /// The pack at `path`, or the one the scene at `path` cooks to.
    fn of(path: &Path, options: &Options) -> Self {
        let name = options.value("--asset");
        let subdivision = options.value("--subdivision").map(|how| match how {
            "cage" => Subdivision::Cage,
            "refined" => Subdivision::Refined,
            "hull" => Subdivision::Hull,
            _ => panic!("--subdivision takes cage, refined or hull, not {how}"),
        });
        let is_pack = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("orr"));
        let (source, archive, asset) = if is_pack {
            assert!(
                subdivision.is_none(),
                "--subdivision applies to a stage as it cooks, not to a pack"
            );
            let archive = Archive::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let asset = pick_scene(&archive, name);
            (PackSource::File(path.to_owned()), archive, asset)
        } else {
            assert!(name.is_none(), "--asset names a scene of a pack");
            let bytes = cook(path, subdivision);
            let archive = Archive::from_memory(Arc::clone(&bytes)).expect("the cooked pack");
            (PackSource::Memory(bytes), archive, ASSET.into())
        };
        let (cage, cages) = own_and_others(&archive, Class::Subd, &asset);
        let (groom, grooms) = own_and_others(&archive, Class::Groom, &asset);
        for other in cages.iter().chain(&grooms) {
            log::warn!(
                "{other}: the viewer places only the stage's own cage and groom, so it is left out"
            );
        }
        Self {
            source,
            archive,
            asset,
            cage,
            groom,
        }
    }
}

/// The scene `name` of a pack, or its only one.
fn pick_scene(archive: &Archive, name: Option<&str>) -> String {
    let scenes: Vec<&str> = entries(archive, Class::Layout)
        .filter_map(|e| archive.name(e).strip_suffix(&names::layout("")))
        .filter(|s| !Lods::is_companion(archive, s))
        .collect();
    match (name, scenes.as_slice()) {
        (Some(n), _) if scenes.contains(&n) => n.to_owned(),
        (None, [one]) => (*one).to_owned(),
        (None, []) => panic!("the pack holds no scene"),
        _ => panic!("the pack holds scenes {scenes:?}; pick one with --asset"),
    }
}

/// Cooks the scene at `path` into a pack in memory, logging what the cook warned of. A stage's
/// Catmull-Clark meshes cook by `subdivision`, or else as cages, unless a model the viewer doesn't
/// place holds one; they then cook as triangles on the same surface.
fn cook(path: &Path, subdivision: Option<Subdivision>) -> Arc<[u8]> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    let usd = match ext.as_deref() {
        Some("usd" | "usda" | "usdc" | "usdz") => true,
        Some("gltf" | "glb") => false,
        _ => panic!(
            "{}: scene-viewer reads .usd, .usda, .usdc, .usdz, .gltf, .glb and .orr files",
            path.display()
        ),
    };
    // The pack and the cook's warnings.
    let cook_source = |source| {
        let manifest = Manifest {
            archives: vec![ArchiveSpec::new(
                Target::Memory,
                vec![AssetSpec {
                    name: ASSET.into(),
                    source,
                }],
            )],
        };
        orr_cook::cook(&manifest, &Default::default()).map(|mut cooked| {
            let warnings: Vec<String> = cooked
                .report
                .assets
                .iter()
                .flat_map(|a| a.warnings.iter().cloned())
                .collect();
            (
                cooked.memory.pop().expect("the cook wrote a pack"),
                warnings,
            )
        })
    };
    let cook_usd = |subdivision| {
        cook_source(Source::Usd {
            path: path.to_owned(),
            settings: UsdSettings {
                subdivision,
                ..UsdSettings::default()
            },
        })
        .unwrap_or_else(|e| {
            let hint = match subdivision {
                Subdivision::Cage => "; --subdivision refined or hull cooks its cages as triangles",
                Subdivision::Refined => "; --subdivision hull cooks its cages' control faces",
                Subdivision::Hull => "",
            };
            panic!("cooking {}: {e}{hint}", path.display())
        })
    };
    let (pack, warnings) = if !usd {
        if subdivision.is_some() {
            log::warn!("--subdivision applies to USD stages only");
        }
        let source = Source::Gltf {
            path: path.to_owned(),
            settings: GltfSettings::default(),
        };
        cook_source(source).unwrap_or_else(|e| panic!("cooking {}: {e}", path.display()))
    } else if let Some(subdivision) = subdivision {
        cook_usd(subdivision)
    } else {
        let cooked = cook_usd(Subdivision::Cage);
        let archive = Archive::from_memory(Arc::clone(&cooked.0)).expect("the cooked pack");
        match own_and_others(&archive, Class::Subd, ASSET).1.first() {
            Some(other) => {
                log::warn!(
                    "{other}: the viewer places only the stage's own cage, so its Catmull-Clark \
                     meshes cook as triangles"
                );
                cook_usd(Subdivision::Refined)
            }
            None => cooked,
        }
    };
    for warning in &warnings {
        log::warn!("{warning}");
    }
    pack
}

/// Whether the pack holds an entry of `class`, cages or grooms, of the model the partitions of scene
/// `asset` cook into, which the viewer places as no partition does, and the scene's other entries of
/// the class, which nothing would place.
fn own_and_others(archive: &Archive, class: Class, asset: &str) -> (bool, Vec<String>) {
    let whole = names::ModelName::WHOLE;
    let placed = AssetId::from_name(&match class {
        Class::Subd => whole.subd(asset),
        _ => whole.groom(asset),
    });
    let of_scene = format!("{asset}/");
    let mut own = false;
    let mut others = Vec::new();
    for e in entries(archive, class) {
        if e.id == placed {
            own = true;
        } else if archive.name(e).starts_with(&of_scene) {
            others.push(archive.name(e).to_owned());
        }
    }
    (own, others)
}

/// The scene's camera `name`, by its name or the end of its USD prim path, or its only camera;
/// `None` for a scene with no camera and no `name`.
fn pick_camera(layout: &Layout, name: Option<&str>) -> Option<CameraSource> {
    let cameras: Vec<&CameraSource> = layout.partitions.iter().flat_map(|p| &p.cameras).collect();
    let names = || cameras.iter().map(|c| c.name.as_str()).collect::<Vec<_>>();
    let picked: Vec<&&CameraSource> = match name {
        Some(n) => match cameras.iter().find(|c| c.name == n) {
            Some(c) => vec![c],
            None => cameras
                .iter()
                .filter(|c| c.name.ends_with(&format!("/{n}")))
                .collect(),
        },
        None => cameras.iter().collect(),
    };
    match (picked.as_slice(), name) {
        ([c], _) => Some((**c).clone()),
        ([], None) => None,
        ([], Some(n)) => panic!("no camera {n} among {:?}", names()),
        (_, Some(n)) => panic!(
            "{n} names several cameras: {:?}",
            picked.iter().map(|c| &c.name).collect::<Vec<_>>()
        ),
        (_, None) => panic!(
            "the scene has cameras {:?}; pick one with --camera",
            names()
        ),
    }
}

/// A camera that frames the bounds of what the scene places without a pose, from
/// [`FRAMING_VIEW`], and their center, for a scene with no camera or a film around it.
fn framing_camera(archive: &Archive, asset: &str) -> (CameraSource, Vec3) {
    let layout = entry_head(archive, AssetId::from_name(&names::layout(asset)));
    let layout = LayoutInfo::parse(&layout.expect("the scene's layout")).expect("a layout");
    let model_bounds = |id| {
        let head = entry_head(archive, id)?;
        Some(ModelInfo::parse(&head).expect("a model").header.bounds)
    };
    let posed: Vec<AssetId> = layout
        .partitions
        .iter()
        .flat_map(|p| p.posed.clone())
        .collect();
    let mut bounds = Aabb::EMPTY;
    for m in std::iter::once(names::ModelName::WHOLE).chain(
        (0..layout.partitions.len() as u32)
            .map(|p| names::ModelName::new(names::ModelBase::Partition(p))),
    ) {
        let id = AssetId::from_name(&m.entry(asset));
        if let Some(b) = model_bounds(id).filter(|_| !posed.contains(&id)) {
            bounds.union(&b);
        }
    }
    let mut corners = |b: Aabb, to_scene: &dyn Fn(Vec3) -> Vec3| {
        let (lo, hi) = (Vec3::from(b.min), Vec3::from(b.max));
        for c in 0..8 {
            let p = Vec3::select(BVec3::new(c & 1 != 0, c & 2 != 0, c & 4 != 0), hi, lo);
            bounds.extend(to_scene(p).to_array());
        }
    };
    for s in layout.partitions.iter().flat_map(|p| &p.splats) {
        let head = entry_head(archive, s.field).expect("a placed splat field");
        let header = SplatsHeader::parse(&head).expect("a splat field");
        if header.count > 0 {
            corners(header.bounds, &|p| s.position.as_vec3() + s.linear * p);
        }
    }
    let sources: HashSet<AssetId> = layout
        .partitions
        .iter()
        .flat_map(|p| p.sources.iter().copied())
        .collect();
    for e in entries(archive, Class::InstancePage) {
        let page = read_blob(archive, e, 0);
        let info = InstancePageInfo::parse(&page).expect("an instance page");
        if !sources.contains(&info.header.source) {
            continue;
        }
        let records = read_blob(archive, e, 1);
        let (cell, records) = instance::decode(&page, &records).expect("an instance page");
        let models: Vec<Aabb> = info
            .prototypes
            .iter()
            .map(|p| model_bounds(p.model).expect("a placed model"))
            .collect();
        let origin = IVec3::from(cell).as_vec3() * (info.header.cell_log2 as f32).exp2();
        for (prototype, placed) in records {
            corners(models[usize::from(prototype)], &|p| {
                origin + placed.transform_point3(p)
            });
        }
    }
    assert!(
        bounds != Aabb::EMPTY,
        "the scene has no camera and nothing outside rigs to frame; give it a camera"
    );
    let (lo, hi) = (Vec3::from(bounds.min), Vec3::from(bounds.max));
    let center = (lo + hi) * 0.5;
    let radius = ((hi - lo).length() * 0.5).max(0.01);
    let distance = radius / (FOV_Y * 0.5).sin();
    let eye = center + FRAMING_VIEW.normalize() * distance;
    let camera = CameraSource {
        name: "framing".into(),
        position: eye.as_dvec3(),
        rotation: view::look_at_quat(eye, center, Vec3::Y).inverse(),
        // Near enough to fly up to what a large scene places.
        near: (distance * 1e-3).min(0.05),
        frame: CameraFrame::Fov {
            fov_y: FOV_Y,
            aspect: None,
        },
    };
    (camera, center)
}

/// `--fog`'s `DENSITY,FALLOFF` as height fog.
fn parse_fog(f: &str) -> HeightFog {
    let [density, falloff_height] = parse_floats(f, "--fog takes DENSITY,FALLOFF");
    HeightFog {
        density,
        falloff_height,
        ..FOG
    }
}

/// `N` comma-separated numbers.
fn parse_floats<const N: usize>(text: &str, usage: &str) -> [f32; N] {
    text.split(',')
        .map(|v| v.parse().expect(usage))
        .collect::<Vec<f32>>()
        .try_into()
        .expect(usage)
}

/// One image of a `--shots` run.
struct Shot {
    out: PathBuf,
    /// Elevation and azimuth of the first sun, degrees.
    sun: Option<[f32; 2]>,
    fog: Option<HeightFog>,
}

/// The shots of a `--shots` file, one a line, blank lines skipped.
fn read_shots(path: &Path) -> Vec<Shot> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let folder = path.parent().expect("a file's folder");
    let shots: Vec<Shot> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let mut words = line.split_whitespace();
            let mut shot = Shot {
                out: folder.join(words.next().expect("a shot names its output")),
                sun: None,
                fog: None,
            };
            while let Some(flag) = words.next() {
                let value = words
                    .next()
                    .unwrap_or_else(|| panic!("{flag} takes a value"));
                match flag {
                    "--sun" => {
                        shot.sun = Some(parse_floats(value, "--sun takes ELEVATION,AZIMUTH"));
                    }
                    "--fog" => shot.fog = Some(parse_fog(value)),
                    _ => panic!(
                        "{}: a shot takes --sun and --fog, not {flag}",
                        path.display()
                    ),
                }
            }
            shot
        })
        .collect();
    assert!(!shots.is_empty(), "{}: no shots", path.display());
    shots
}

/// The scene's path: the first of the example's own arguments that is neither a flag nor a
/// flag's value.
fn scene_path(options: &Options) -> PathBuf {
    const TAKE_VALUES: [&str; 18] = [
        "--asset",
        "--view",
        "--grade",
        "--local-exposure",
        "--camera",
        "--width",
        "--fog",
        "--sun",
        "--sun-radius",
        "--photons",
        "--ev100",
        "--speed",
        "--shots",
        "--reconstruction",
        "--path",
        "--fps",
        "--ffmpeg",
        "--settle",
    ];
    let mut args = options.rest.iter();
    while let Some(a) = args.next() {
        if TAKE_VALUES.contains(&a.as_str()) {
            args.next();
        } else if !a.starts_with("--") {
            return PathBuf::from(a);
        }
    }
    panic!("usage: scene-viewer SCENE [options]");
}

/// What the panel changes while the view runs, starting where the flags put it.
#[derive(Clone, PartialEq)]
struct Settings {
    atmosphere: Atmosphere,
    /// The sky's suns, at most [`MAX_SKY_LIGHTS`].
    suns: Vec<Sun>,
    exposure: Exposure,
    /// Ray reconstruction while not the reference.
    reconstruction: bool,
    reference: bool,
}

/// A directional light the sky takes as a sun.
#[derive(Clone, Copy, PartialEq)]
struct Sun {
    /// The light's id, none until the frame that adds it.
    id: Option<LightId>,
    /// Whether it is the scene's own, which the panel changes but does not remove.
    scene: bool,
    light: DirectionalLight,
}

/// The ids of `suns`, all of them added.
fn sun_ids(suns: &[Sun]) -> Vec<LightId> {
    suns.iter().map(|s| s.id.expect("an added sun")).collect()
}

/// The panel over a windowed run's view.
struct Panel {
    overlay: Overlay,
    /// The height fog the panel turns on.
    fog: HeightFog,
    /// The fixed exposure the panel switches to while it has read none from the view.
    ev100: f32,
    reconstruction_available: bool,
    /// How fast the keys move, in m/s.
    speed: f32,
    perf: Perf,
    /// When the last frame was counted.
    shown: Option<Instant>,
    /// The exposure of the view's newest completed render, as of the last frame.
    telemetry: Option<ExposureTelemetry>,
}

/// The aerosol presets the panel offers.
fn aerosols() -> [(&'static str, Aerosol); 6] {
    [
        ("clean continental", Aerosol::clean_continental()),
        ("continental average", Aerosol::continental_average()),
        ("urban", Aerosol::urban()),
        ("desert", Aerosol::desert()),
        ("maritime clean", Aerosol::maritime_clean()),
        ("global mean", Aerosol::default()),
    ]
}

impl Panel {
    /// Counts a frame, with `stats` the last completed frame's, from the second on, and returns
    /// the seconds since the one before, 0 at the first.
    fn count_frame(&mut self, stats: &FrameStats) -> f32 {
        let now = Instant::now();
        let Some(last) = self.shown.replace(now) else {
            return 0.0;
        };
        let dt = now - last;
        self.perf.add(dt.as_secs_f64(), stats);
        dt.as_secs_f32()
    }

    /// Lays the panel out for `input`, changing `settings`, with `mean_frames` frames in the
    /// reference's mean, and returns what it asks of the window.
    fn show(
        &mut self,
        input: egui::RawInput,
        settings: &mut Settings,
        mean_frames: u32,
        grade: Option<&GradeFile>,
    ) -> egui::PlatformOutput {
        let Self {
            overlay,
            fog,
            ev100,
            reconstruction_available,
            speed,
            perf,
            shown: _,
            telemetry,
        } = self;
        overlay.run(input, |ui| {
            egui::Window::new("scene-viewer")
                .default_pos([16.0, 16.0])
                .default_width(320.0)
                .vscroll(true)
                .show(ui.ctx(), |ui| {
                    egui::CollapsingHeader::new("Timing").show(ui, |ui| ui.label(perf.figures()));
                    egui::CollapsingHeader::new("View")
                        .default_open(true)
                        .show(ui, |ui| {
                            if cfg!(target_os = "macos") {
                                ui.label(
                                    "Click the scene to look around. Esc releases the pointer.",
                                );
                            }
                            ui.label("WASD move   ·   Q/E down/up   ·   Shift boost");
                            if let Some(g) = grade {
                                ui.label(format!("GT7 · {} · C toggles the grade", g.status()));
                            }
                            view_controls(
                                ui,
                                settings,
                                ev100,
                                *reconstruction_available,
                                telemetry.as_ref(),
                                mean_frames,
                            );
                            ui.add(log_slider(speed, 0.01..=1000.0, "move speed (m/s)"));
                        });
                    egui::CollapsingHeader::new("Suns")
                        .default_open(true)
                        .show(ui, |ui| sun_controls(ui, &mut settings.suns));
                    egui::CollapsingHeader::new("Atmosphere")
                        .default_open(true)
                        .show(ui, |ui| {
                            atmosphere_controls(ui, &mut settings.atmosphere, fog);
                        });
                });
        })
    }
}

/// The exposure and how the view renders.
fn view_controls(
    ui: &mut egui::Ui,
    settings: &mut Settings,
    ev100: &mut f32,
    reconstruction_available: bool,
    telemetry: Option<&ExposureTelemetry>,
    mean_frames: u32,
) {
    ui.horizontal(|ui| {
        ui.radio_value(&mut settings.reference, false, "real time");
        ui.radio_value(&mut settings.reference, true, "reference");
    });
    if settings.reference {
        ui.label(format!("{mean_frames} frames in the mean"));
    } else {
        ui.add_enabled(
            reconstruction_available,
            egui::Checkbox::new(&mut settings.reconstruction, "ray reconstruction"),
        );
    }
    let mut auto = matches!(settings.exposure, Exposure::Auto(_));
    if ui.checkbox(&mut auto, "automatic exposure").changed() {
        settings.exposure = if auto {
            Exposure::default()
        } else {
            // Fixed where the automatic exposure was.
            if let Some(t) = telemetry {
                *ev100 = t.adapted_ev100;
            }
            Exposure::Manual { ev100: *ev100 }
        };
    }
    match &mut settings.exposure {
        Exposure::Manual { ev100: fixed } => {
            if ui
                .add(
                    egui::Slider::new(fixed, -6.0..=20.0)
                        .clamping(egui::SliderClamping::Edits)
                        .text("EV100"),
                )
                .changed()
            {
                *ev100 = *fixed;
            }
        }
        Exposure::Auto(_) => {
            if let Some(t) = telemetry {
                ui.label(format!("EV100 {:.2}", t.adapted_ev100));
            }
        }
    }
}

/// The sky's suns: the direction to each, its illuminance and its disc, and suns to add and
/// remove.
fn sun_controls(ui: &mut egui::Ui, suns: &mut Vec<Sun>) {
    let mut remove = None;
    for (i, sun) in suns.iter_mut().enumerate() {
        let name = if sun.scene {
            format!("scene light {i}")
        } else {
            format!("sun {i}")
        };
        ui.push_id(i, |ui| {
            ui.horizontal(|ui| {
                ui.strong(name);
                if !sun.scene && ui.small_button("remove").clicked() {
                    remove = Some(i);
                }
            });
            let light = &mut sun.light;
            let [mut elevation, mut azimuth] = angles(light.direction_to_light);
            let elevation_changed = ui
                .add(egui::Slider::new(&mut elevation, -90.0..=90.0).text("elevation °"))
                .changed();
            let azimuth_changed = ui
                .add(egui::Slider::new(&mut azimuth, -180.0..=180.0).text("azimuth °"))
                .changed();
            if elevation_changed || azimuth_changed {
                light.direction_to_light = direction([elevation, azimuth]);
            }
            let lux = orr_color::luminance(light.illuminance) as f32;
            let mut set = lux;
            if ui.add(log_slider(&mut set, 1e-3..=2e5, "lux")).changed() {
                // The light keeps its color; one without light is white.
                light.illuminance = if lux > 0.0 {
                    light.illuminance * (set / lux)
                } else {
                    Vec3::splat(set)
                };
            }
            let mut radius = light.angular_radius.to_degrees();
            if ui
                .add(log_slider(&mut radius, SUN_RADIUS_DEGREES, "disc radius °"))
                .changed()
            {
                light.angular_radius = radius.to_radians();
            }
        });
        ui.separator();
    }
    if let Some(i) = remove {
        suns.remove(i);
    }
    if ui
        .add_enabled(suns.len() < MAX_SKY_LIGHTS, egui::Button::new("add a sun"))
        .clicked()
    {
        suns.push(Sun {
            id: None,
            scene: false,
            light: sun(),
        });
    }
}

/// The atmosphere's aerosol, air, ground, height fog and night sky. `fog` is the height fog
/// the panel turns on.
fn atmosphere_controls(ui: &mut egui::Ui, atmosphere: &mut Atmosphere, fog: &mut HeightFog) {
    let presets = aerosols();
    let preset = presets
        .iter()
        .find(|(_, a)| *a == atmosphere.aerosol)
        .map_or("custom", |(name, _)| name);
    egui::ComboBox::from_label("aerosol")
        .selected_text(preset)
        .show_ui(ui, |ui| {
            for (name, aerosol) in presets {
                ui.selectable_value(&mut atmosphere.aerosol, aerosol, name);
            }
        });
    ui.add(log_slider(
        &mut atmosphere.aerosol.optical_depth_550,
        0.0..=5.0,
        "aerosol optical depth",
    ));
    ui.add(log_slider(
        &mut atmosphere.rayleigh.density,
        0.0..=10.0,
        "air density",
    ));
    // The viewer's ground is gray.
    let mut ground = atmosphere.ground_albedo.x;
    if ui
        .add(egui::Slider::new(&mut ground, 0.0..=1.0).text("ground albedo"))
        .changed()
    {
        atmosphere.ground_albedo = Vec3::splat(ground);
    }
    ui.add(
        egui::Slider::new(&mut atmosphere.sky_lights, 1..=MAX_FOLDED_LIGHTS)
            .text("suns in the sky"),
    );
    ui.checkbox(&mut atmosphere.night_background, "night sky");
    let mut fogged = atmosphere.height_fog.is_some();
    if ui.checkbox(&mut fogged, "height fog").changed() {
        atmosphere.height_fog = fogged.then_some(*fog);
    }
    if let Some(f) = &mut atmosphere.height_fog {
        ui.add(log_slider(&mut f.density, 1e-6..=1.0, "density /m"));
        ui.add(log_slider(
            &mut f.falloff_height,
            0.1..=10_000.0,
            "falloff m",
        ));
        ui.add(
            egui::Slider::new(&mut f.base_height, -1000.0..=1000.0)
                .clamping(egui::SliderClamping::Edits)
                .text("base m"),
        );
        ui.add(egui::Slider::new(&mut f.droplet_diameter, 5.0..=50.0).text("droplets µm"));
        *fog = *f;
    }
}

/// A logarithmic slider over `range` that clamps what is entered, not the value it starts at.
fn log_slider<'a>(value: &'a mut f32, range: RangeInclusive<f32>, text: &str) -> egui::Slider<'a> {
    egui::Slider::new(value, range)
        .logarithmic(true)
        .clamping(egui::SliderClamping::Edits)
        .text(text)
}
