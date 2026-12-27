//! Dielectrics under a low sun: a pool of wave-displaced water (a producer entry) holding a
//! half-submerged glass sphere and a white ball on its floor, an amber glass slab and a
//! scattering jade block on the ground. Each frame traces one path per pixel, from the first
//! layer its camera ray finds or its surface: Fresnel
//! reflection or refraction, the water's and the amber's absorption, the jade's scattering,
//! and nested media where the glass meets the water. The camera orbits the pool, or with
//! `--dive` bobs through the water's surface, the eye's medium following it. `--turbid` makes the
//! water scatter, so a dive shows the light in it. `--sea N` widens the water by N rings of 2 m
//! patches around the pool, under a ground that grows to cover them, so the producer holds far
//! more caster area than the pool. A still camera averages its frames in a scene-referred hook.
//!
//! `--from under` and `--from above` look at the pool's floor from below its surface and from over it.
//! There the water stands still.
//!
//! `dielectrics [--dive] [--from under|above] [--extent WxH] [--turbid] [--sea N] [--still] [--reference] [--photons N]
//! [--roughness R] [--frames N] [--headless] [--out file.png]`: `--reference` renders the
//! accumulation reference at 64 bounces and 64 dielectric vertices, `--photons` sets the caustic
//! photons each frame (0 turns them off) and `--roughness` the water's specular roughness, 0.02
//! unless told otherwise. Headless runs keep the camera still, render 480 x 270 for 120 frames
//! unless told otherwise and write the last frame as a PNG.

use std::path::Path as File;
use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::gpu::{
    Format, QueueKind, SpecData, TextureDesc, TextureMemory, TextureUsage, TimelinePoint,
};
use orr::lighting::{ReferenceSettings, SceneLightingSettings, ViewLighting};
use orr::math::camera::rh::view;
use orr::math::{Affine3, DVec3, Quat, Vec3};
use orr::output::{
    AccumulatedImage, Accumulator, Display, DisplayRequest, HookPass, ScreenshotRequest, ViewOutput,
};
use orr::pack::material::{Material, slot};
use orr::pack::{AssetId, Target};
use orr::scene::{
    BoundTexture, ClusterTopology, DirectionalLight, DiscProfile, FrameTime, GroupKind,
    GroupWriter, InstanceFlags, InstancesDesc, Lens, Light, MaterialGpu, PackSource, ProducerId,
    Projection, RendererDesc, SceneDesc, TextureFilter, TransformGroupDesc,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_cook::{
    ArchiveSpec, AssetSpec, Manifest, MeshInput, MeshSettings, Source, TextureSettings, Usage,
};
use orr_examples::changes::{Movers, Path, level, scaled, seconds};
use orr_examples::field::{Slab, patch_triangles};
use orr_examples::mesh::MeshBuilder;
use orr_examples::shaders::slab;
use orr_examples::window::Window;
use orr_examples::{
    Capture, Options, Workers, assert_clean, device, environment_map, fixed_time, mount_at,
};

const HEADLESS_EXTENT: [u32; 2] = [480, 270];
const HEADLESS_FRAMES: u64 = 120;
/// s of the waves that a recording shows.
const RECORDED_AT: f64 = 2.0;
/// The frame id the scene is created in, after the pack has mounted.
const FIRST_FRAME: u64 = 500;
const FOV_Y: f32 = 0.8;
/// Unit direction to the sun, 15 degrees above the horizon.
const SUN: Vec3 = Vec3::new(-0.683_012_7, 0.258_819, 0.683_012_7);
/// Lux, linear Rec.709.
const SUN_ILLUMINANCE: Vec3 = Vec3::new(100_000.0, 92_000.0, 80_000.0);
const SKY: &str = "sky";
/// The cooked models, one candidate class each.
const MODELS: [&str; 5] = ["ground", "pool", "glass", "amber", "jade"];
const POND: ProducerId = ProducerId(0);
/// The pool: 4 m square around the origin, 1 m deep, water 0.15 m below its rim.
const POOL_HALF: f32 = 2.0;
const POOL_DEPTH: f32 = 1.0;
const WATER_LEVEL: f32 = -0.15;
/// Radians per second.
const ORBIT_RATE: f64 = 0.15;
/// Where a still camera stands on the orbit, radians.
const STILL_ANGLE: f64 = 0.5;
/// Frames a still camera renders before it starts averaging, while exposure settles.
const ACCUMULATE_AFTER: u32 = 30;
/// The reference's bounces and dielectric vertices.
const REFERENCE_DEPTH: u32 = 64;

fn main() {
    let options = Options::from_args();
    if let Some(c) = run(&options) {
        let path = options.out_path("dielectrics");
        c.save_png(&path);
        log::info!("wrote {}", path.display());
    }
    assert_clean();
}

/// The camera at time `t`: on its orbit around the pool, or bobbing through the water.
fn camera(t: f64, still: bool, dive: bool, from: Option<&str>) -> (Vec3, Vec3) {
    match from {
        Some("under") => return (Vec3::new(1.5, -0.5, 1.5), Vec3::new(-0.6, -0.85, -0.7)),
        Some("above") => return (Vec3::new(1.2, 1.1, 2.2), Vec3::new(-0.1, -1.0, -0.1)),
        Some(from) => panic!("--from {from}"),
        None => {}
    }
    if dive {
        let y = WATER_LEVEL + 0.45 * (t * 0.7).sin() as f32;
        return (
            Vec3::new(1.4, y, 1.4),
            Vec3::new(-1.0, WATER_LEVEL - 0.1, -1.2),
        );
    }
    let angle = if still {
        STILL_ANGLE
    } else {
        STILL_ANGLE + t * ORBIT_RATE
    };
    let eye = Vec3::new(angle.sin() as f32 * 6.0, 1.7, angle.cos() as f32 * 6.0);
    (eye, Vec3::new(0.0, -0.3, 0.0))
}

/// Runs the example; headless runs and runs with `--out` return their last frame.
pub(crate) fn run(options: &Options) -> Option<Capture> {
    let gpu = device();
    let mut window = (!options.headless).then(|| Window::new("orr dielectrics", 1920, 1080));
    let desc = RendererDesc::default();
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
    if std::env::var_os("ORR_REC").is_some() {
        orr_examples::enable_reconstruction(&mut renderer);
    }
    let _workers = Workers::machine(renderer.loading());
    let sea: u32 = options
        .value("--sea")
        .map_or(0, |n| n.parse().expect("--sea takes a count of rings"));
    let reach = POOL_HALF * (1 + sea) as f32;
    // Over the pool's near rim, where the low sun shines through the glass ball.
    let ball = |x: f32, z: f32, velocity: Vec3| {
        Some(Path {
            from: Vec3::new(x, 0.35, z),
            velocity,
            size: 0.35,
        })
    };
    let mut movers = Movers::load(
        &mut renderer,
        [
            ball(-2.6, 2.9, Vec3::X * 0.8),
            None,
            ball(2.9, 2.0, Vec3::NEG_Z * 0.8),
            None,
        ],
        0.0,
    );
    let (mount, mut frame) = mount_at(&mut renderer, PackSource::Memory(cook(reach)), FIRST_FRAME);

    let scene = renderer
        .create_scene(
            &SceneDesc {
                global_instances: 16,
                ..SceneDesc::default()
            },
            &lighting_settings(options),
        )
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);
    let models = MODELS.map(|name| {
        renderer
            .model(mount, AssetId::from_name(name))
            .unwrap_or_else(|e| panic!("model {name}: {e}"))
    });
    let environment = environment_map(&renderer, gpu, mount, SKY, Affine3::IDENTITY);
    let slab_kernel = renderer
        .compute_pipeline(&slab::MODULE, "main", SpecData::default())
        .expect("slab pipeline");
    let pond = Slab {
        patches: 2 + 2 * sea,
        patch_size: POOL_HALF,
        corner: [-reach; 2],
        level: WATER_LEVEL,
        amplitude: 0.015,
    };
    let patch = patch_triangles();
    let topology = [ClusterTopology {
        vertex_count: 81,
        triangles: &patch,
    }];

    frame += 1;
    let listed = [scene];
    let f = renderer
        .begin_frame(FrameDesc {
            time: fixed_time(frame),
            scenes: &listed,
            display: None,
        })
        .expect("begin frame");
    let turbid = options.has("--turbid");
    let water = Material {
        base_color: [1.0; 3],
        specular_roughness: options
            .value("--roughness")
            .map_or(0.02, |r| r.parse().expect("--roughness takes a number")),
        specular_ior: 1.333,
        transmission_weight: 1.0,
        transmission_color: orr_examples::rec2020([0.62, 0.86, 0.9]).to_array(),
        transmission_depth: 1.5,
        transmission_scatter: if turbid {
            orr_examples::rec2020([0.9, 1.1, 1.1]).to_array()
        } else {
            [0.0; 3]
        },
        ..Material::default()
    };
    let water = f
        .materials()
        .create(&MaterialGpu::new(
            &water,
            &[BoundTexture::NONE; slot::COUNT],
        ))
        .expect("water");
    let mut w = f.scene(scene).expect("scene writer");
    let group = w
        .create_transform_group(&TransformGroupDesc {
            count: models.len() as u32 + 1,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: DVec3::ZERO,
        })
        .expect("transform group");
    w.transforms(group, 0, models.len() as u32 + 1)
        .expect("transforms")
        .fill(Affine3::IDENTITY.into());
    for (i, &model) in models.iter().enumerate() {
        w.add_instances(&InstancesDesc {
            model,
            copies: 1,
            transforms: group,
            first: i as u32,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: 1000.0,
            animation_range: 0.0,
            user_tag: 0,
        })
        .expect("instances");
    }
    let water_set = [water];
    w.set_producer(
        POND,
        Some(&pond.desc(&topology, &water_set, (group, models.len() as u32))),
    )
    .expect("pond");
    let sun = |direction_to_light: Vec3| DirectionalLight {
        direction_to_light,
        illuminance: orr_examples::rec2020(SUN_ILLUMINANCE),
        angular_radius: 0.004_65,
        disc: DiscProfile::LimbDarkened,
    };
    let sun_light = w.add_light(&Light::Directional(sun(SUN))).expect("sun");
    w.set_environment(environment.gpu());
    drop(w);
    f.end().expect("end frame");

    let headless_extent = options.extent(HEADLESS_EXTENT);
    let headless_target = options.headless.then(|| {
        let [w, h] = headless_extent;
        gpu.create_texture(
            &TextureDesc::d2(
                Format::Rgba8Unorm,
                w,
                h,
                TextureUsage::STORAGE | TextureUsage::SAMPLED,
            ),
            TextureMemory::Dedicated,
            "dielectrics target",
        )
        .expect("headless target")
    });
    let capture = options.headless || options.out.is_some();
    let still = options.headless || options.has("--still");
    let dive = options.has("--dive");
    let from = options.value("--from");
    let headless_extent = options.extent(HEADLESS_EXTENT);
    let recording = std::env::var_os("ORR_REC").is_some();
    let average_frames = still && !dive && from.is_none();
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
    let mut average = Accumulator::new(
        gpu,
        desc.frames_in_flight,
        ACCUMULATE_AFTER,
        AccumulatedImage::Mean,
    )
    .expect("accumulator");
    let frames = options
        .frames
        .or_else(|| options.headless.then_some(HEADLESS_FRAMES));
    let started = Instant::now();
    let mut previous = 0.0;
    let mut last: Option<(u64, TimelinePoint)> = None;
    for i in 0.. {
        if !recording && frames.is_some_and(|n| i >= n) {
            break;
        }
        if let Some(w) = window.as_mut()
            && !w.pump_showing_paths(&renderer)
        {
            break;
        }
        let final_frame = !recording && frames.is_some_and(|n| i + 1 == n);
        // Headless runs step a fixed clock, so they repeat exactly.
        let t = if from.is_some() {
            RECORDED_AT
        } else if options.headless {
            fixed_time(i).absolute
        } else {
            started.elapsed().as_secs_f64()
        };
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + t,
            delta: (t - previous) as f32,
        };
        previous = t;
        let (eye, target) = camera(t, still, dive, from);
        // The pixels flip the eye's medium where the near plane crosses the surface.
        let lighting = ViewLighting {
            camera_medium: ((dive || from == Some("under")) && eye.y < WATER_LEVEL)
                .then_some(water),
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
        let (extent, view_target) = match (&headless_target, f.display()) {
            (Some(t), _) => (headless_extent, ViewTarget::Texture(t)),
            (None, Some((_, extent))) => (extent, ViewTarget::Display),
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        let view = LitView {
            scene,
            history,
            position: eye.as_dvec3(),
            rotation: view::look_at_quat(eye, target, Vec3::Y).inverse(),
            projection: Projection {
                fov_y: FOV_Y,
                near: 0.05,
            },
            lens: Lens::default(),
            camera_cut: false,
            not_rendering_scene: false,
            screenshot: (capture && final_frame)
                .then_some(ScreenshotRequest::Display { include_ui: false }),
            texture_filter: TextureFilter::Hardware,
            target: view_target,
        };
        let output = ViewOutput::default();
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        {
            let mut w = f.scene(scene).expect("scene writer");
            // Five degrees a second about the vertical.
            let turn = seconds("sun-moves").unwrap_or(0.0) as f32 * 5.0_f32.to_radians();
            let light = Light::Directional(sun(Quat::from_rotation_y(turn) * SUN));
            w.set_light(sun_light, &scaled(&light, level("sun")))
                .expect("sun");
            movers.update(&mut w);
        }
        // The waves run where the things in them move.
        let t = seconds("objects").unwrap_or(t);
        f.update_scenes(&mut |c| pond.record(c, POND, slab_kernel, t as f32))
            .expect("update scenes");
        let mut average = average
            .hook(f.id(), extent, false)
            .expect("accumulate hook");
        let mut hooks = ViewHooks {
            scene_referred: average_frames
                .then_some(&mut average as &mut dyn FnMut(&mut HookPass<'_, '_>)),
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
    drop(headless_target);
    drop(environment);
    drop(display);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    captured
}

/// The scene's lighting settings: `--photons N` caustic photons each frame.
fn lighting_settings(options: &Options) -> SceneLightingSettings {
    let mut settings = SceneLightingSettings::default();
    if let Some(n) = options.value("--photons") {
        settings.caustics.photons = n.parse().expect("--photons takes a count");
    }
    settings
}

/// The ground around the pool, out to at least `reach` m from its center, the pool's tiled
/// inside, and the glass, amber and jade objects, cooked with the sky into an in-memory pack.
fn cook(reach: f32) -> Arc<[u8]> {
    let ground = Material {
        base_color: orr_examples::rec2020([0.48, 0.45, 0.4]).to_array(),
        specular_roughness: 0.8,
        ..Material::default()
    };
    let tiles = Material {
        base_color: orr_examples::rec2020([0.55, 0.75, 0.78]).to_array(),
        specular_roughness: 0.35,
        ..Material::default()
    };
    let ball = Material {
        base_color: [0.85; 3],
        specular_roughness: 0.4,
        ..Material::default()
    };
    let glass = Material {
        base_color: [1.0; 3],
        specular_roughness: 0.0,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        ..Material::default()
    };
    let amber = Material {
        transmission_color: orr_examples::rec2020([0.95, 0.55, 0.15]).to_array(),
        transmission_depth: 0.2,
        ..glass
    };
    let jade = Material {
        specular_roughness: 0.15,
        transmission_color: orr_examples::rec2020([0.35, 0.7, 0.45]).to_array(),
        transmission_depth: 0.1,
        transmission_scatter: orr_examples::rec2020([0.5, 0.3, 0.45]).to_array(),
        transmission_scatter_anisotropy: 0.3,
        ..glass
    };

    let (h, p) = (reach.max(20.0), POOL_HALF);
    let flat = |x0: f32, z0: f32, x1: f32, z1: f32| {
        [
            Vec3::new(x0, 0.0, z1),
            Vec3::new(x1, 0.0, z1),
            Vec3::new(x1, 0.0, z0),
            Vec3::new(x0, 0.0, z0),
        ]
    };
    let mut around = MeshBuilder::default();
    for corners in [
        flat(-h, p, h, h),
        flat(-h, -h, h, -p),
        flat(-h, -p, -p, p),
        flat(p, -p, h, p),
    ] {
        around.quad(0, corners, 8);
    }
    // The pool's floor and walls, facing inward.
    let d = POOL_DEPTH;
    let c = Vec3::new;
    let mut walls = MeshBuilder::default();
    for corners in [
        [c(-p, -d, p), c(p, -d, p), c(p, -d, -p), c(-p, -d, -p)],
        [c(-p, -d, p), c(-p, -d, -p), c(-p, 0.0, -p), c(-p, 0.0, p)],
        [c(p, -d, -p), c(p, -d, p), c(p, 0.0, p), c(p, 0.0, -p)],
        [c(-p, -d, -p), c(p, -d, -p), c(p, 0.0, -p), c(-p, 0.0, -p)],
        [c(p, -d, p), c(-p, -d, p), c(-p, 0.0, p), c(p, 0.0, p)],
    ] {
        walls.quad(0, corners, 4);
    }
    walls.sphere(1, Vec3::new(-0.9, -POOL_DEPTH + 0.35, -0.6), 0.35, 24);
    let mut sphere = MeshBuilder::default();
    sphere.sphere(0, Vec3::new(0.8, WATER_LEVEL, 0.6), 0.5, 32);
    let mut slab = MeshBuilder::default();
    slab.cuboid(0, Vec3::new(-4.6, 0.0, 0.6), Vec3::new(-3.2, 0.12, 1.6), 1);
    let mut block = MeshBuilder::default();
    block.cuboid(0, Vec3::new(3.0, 0.0, -2.0), Vec3::new(3.8, 0.8, -1.2), 1);

    let mesh = |name: &str, mesh: MeshInput, materials: Vec<Material>| AssetSpec {
        name: name.into(),
        source: Source::Mesh {
            mesh,
            materials,
            settings: MeshSettings::default(),
        },
    };
    let dir = std::env::temp_dir().join(format!("orr-dielectrics-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let sky = dir.join("sky.hdr");
    write_sky(&sky);
    let [g, pool, glass_name, amber_name, jade_name] = MODELS;
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![
                AssetSpec {
                    name: SKY.into(),
                    source: Source::Texture {
                        path: sky,
                        settings: TextureSettings {
                            usage: Usage::Environment {
                                light_threshold: None,
                                max_lights: 0,
                            },
                            ..TextureSettings::default()
                        },
                    },
                },
                mesh(g, around.finish(), vec![ground]),
                mesh(pool, walls.finish(), vec![tiles, ball]),
                mesh(glass_name, sphere.finish(), vec![glass]),
                mesh(amber_name, slab.finish(), vec![amber]),
                mesh(jade_name, block.finish(), vec![jade]),
            ],
        )],
    };
    let pack = orr_cook::cook(&manifest, &Default::default())
        .expect("cook")
        .memory
        .remove(0);
    let _ = std::fs::remove_dir_all(&dir);
    pack
}

/// Writes a gradient from a bright horizon to a blue zenith with a glow around the sun, over a
/// dim ground, as a 1024 x 512 equirectangular Radiance HDR file.
fn write_sky(path: &File) {
    let (w, h) = (1024u32, 512u32);
    let mut bytes = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n").into_bytes();
    for y in 0..h {
        for x in 0..w {
            let (theta, phi) = (
                (y as f32 + 0.5) / h as f32 * std::f32::consts::PI,
                (x as f32 + 0.5) / w as f32 * std::f32::consts::TAU - std::f32::consts::PI,
            );
            let d = Vec3::new(
                theta.sin() * phi.sin(),
                theta.cos(),
                -theta.sin() * phi.cos(),
            );
            bytes.extend(rgbe(sky_radiance(d)));
        }
    }
    std::fs::write(path, bytes).unwrap_or_else(|e| panic!("writing {}: {e}", path.display()));
}

/// Sky radiance in nits, linear Rec.709, along unit direction `d`.
fn sky_radiance(d: Vec3) -> Vec3 {
    let glow = 6.0 * (60.0 * (d.dot(SUN) - 1.0)).exp();
    if d.y < 0.0 {
        return Vec3::new(0.55, 0.52, 0.48) * 6000.0;
    }
    let horizon = Vec3::new(0.85, 0.9, 1.0) * 5000.0;
    let zenith = Vec3::new(0.2, 0.38, 1.0) * 4000.0;
    horizon.lerp(zenith, d.y.sqrt()) * (1.0 + glow)
}

/// Radiance's shared-exponent encoding of `c`.
fn rgbe(c: Vec3) -> [u8; 4] {
    let v = c.max_element();
    if v < 1e-30 {
        return [0; 4];
    }
    let e = v.log2().floor() as i32 + 1;
    let scale = 256.0 / 2f32.powi(e);
    let m = |x: f32| (x * scale).clamp(0.0, 255.0) as u8;
    [m(c.x), m(c.y), m(c.z), (e + 128) as u8]
}
