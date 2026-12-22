//! A Lottie animation as beveled solids in a photo studio: a dark blue backdrop that runs into a
//! satin floor, softboxes, and a camera that drifts around it. Layers can be glass. `orr_lottie`
//! rebuilds the solids for every frame and hands them to the scene as producers. A window plays the
//! animation over and over with ray reconstruction where the device has it. Headless runs average
//! many samples per image over an open shutter, so what moves blurs.
//!
//! `lottie [--file animation.json] [--glass LAYER]... [--at SECONDS] [--sequence DIR]
//! [--seconds N] [--samples N] [--extent WxH] [--frames N] [--headless] [--out file.png]`: without
//! `--file` it plays the orr logo with its mark in glass. `--glass` makes the layers of a name
//! glass. A headless run writes the image at `--at`, 0 being the start, or the finished animation
//! without it. `--sequence` writes an image per frame of the animation's rate instead, from `--at`
//! or the start, for `--seconds` or until the animation has rested a while. Their names in `DIR`
//! count frames from the animation's start, as `0000.png`. `--samples` is the samples each image
//! averages, 64 unless given.

use std::f32::consts::FRAC_PI_2;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::gpu::{Format, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint};
use orr::lighting::{ReferenceSettings, SceneLightingSettings, ViewLighting};
use orr::math::camera::rh::view;
use orr::math::{Affine3, DVec3, Vec3};
use orr::output::{
    AccumulatedImage, Accumulator, Display, DisplayRequest, Exposure, HookPass, ScreenshotRequest,
    ViewOutput,
};
use orr::pack::material::Material;
use orr::pack::{AssetId, Target};
use orr::scene::{
    FrameTime, GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Lens, Light, PackSource,
    ProducerId, Projection, RendererDesc, SceneDesc, TextureFilter, TransformGroupDesc,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_cook::{ArchiveSpec, AssetSpec, Manifest, MeshSettings, Source};
use orr_examples::mesh::MeshBuilder;
use orr_examples::window::Window;
use orr_examples::{
    Capture, Options, Workers, assert_clean, device, enable_reconstruction, fixed_time, mount_at,
    rec2020,
};
use orr_lottie::{Animation, Look, Part, Player, PlayerDesc, PlayerKernel, Solid};

const EXTENT: [u32; 2] = [960, 540];
const SAMPLES: u64 = 64;
/// The frame id the scene is created in, after the studio has mounted.
const FIRST_FRAME: u64 = 100;
const STUDIO: &str = "studio";
/// Half the backdrop's width, where its wall stands on the z axis, and the radius of the curve
/// from the floor into it, in m, and the steps the curve takes.
const HALF: f32 = 16.0;
const WALL: f32 = -5.5;
const RADIUS: f32 = 3.0;
const CURVE: u32 = 64;
/// The logo's layers that make up its mark.
const MARK: [&str; 3] = ["Streak Shape 1", "Streak Shape 2", "Streak Shape 3"];
/// m the animation's longer side takes.
const SIZE: f64 = 2.4;
/// m from the floor to the animation's middle.
const HEIGHT: f64 = 0.55;
/// How deep the solids are and how round their edges, as shares of the longer side.
const DEPTH: f64 = 0.055;
const BEVEL: f64 = 0.009;
const TOLERANCE: f64 = 2.5e-5;
/// Seconds the finished animation rests before a window plays it again.
const REST: f64 = 2.0;
/// The share of a frame the shutter is open.
const SHUTTER: f64 = 0.5;
const FOV_Y: f32 = 0.45;
/// m from the camera to the animation.
const DISTANCE: f64 = 2.9;
/// Radians the camera starts at to the animation's side, and radians it drifts in a second.
const YAW: f64 = -0.5;
const DRIFT: f64 = 0.075;
const PITCH: f64 = 0.1;
const EV100: f32 = 5.9;

fn main() {
    let options = Options::from_args();
    if let Some(c) = run(&options) {
        let path = options.out_path("lottie");
        c.save_png(&path);
        log::info!("wrote {}", path.display());
    }
    assert_clean();
}

fn cook() -> Arc<[u8]> {
    // A floor that curves up into a wall, so no line parts them.
    let mut studio = MeshBuilder::default();
    let mut profile = vec![(Vec3::new(-HALF, 0.0, 12.0), Vec3::Y)];
    for i in 0..=CURVE {
        let (sin, cos) = (FRAC_PI_2 * i as f32 / CURVE as f32).sin_cos();
        let center = Vec3::new(-HALF, RADIUS, WALL + RADIUS);
        let normal = Vec3::new(0.0, cos, sin);
        profile.push((center - RADIUS * normal, normal));
    }
    profile.push((Vec3::new(-HALF, 14.0, WALL), Vec3::Z));
    studio.sweep(0, &profile, Vec3::X * 2.0 * HALF);
    let satin = Material {
        base_color: rec2020([0.009, 0.015, 0.03]).to_array(),
        specular_roughness: 0.4,
        specular_weight: 0.35,
        ..Material::default()
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![AssetSpec {
                name: STUDIO.into(),
                source: Source::Mesh {
                    mesh: studio.finish(),
                    materials: vec![satin],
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

/// A softbox of `size` m at `from`, facing `to`.
fn softbox(from: DVec3, to: DVec3, size: [f32; 2], color: [f32; 3], nits: f32) -> Light {
    let forward = (to - from).normalize().as_vec3();
    let right = Vec3::Y.cross(forward).normalize();
    Light::Rect {
        center: from,
        edge_x: right * size[0],
        edge_y: forward.cross(right) * size[1],
        luminance: rec2020(color) * nits,
        shaping: None,
        shadows: true,
    }
}

/// `flag`'s number, or `default`.
fn number(options: &Options, flag: &str, default: f64) -> f64 {
    options.value(flag).map_or(default, |v| {
        v.parse()
            .unwrap_or_else(|e| panic!("{flag} takes a number: {e}"))
    })
}

/// Runs the example; headless runs without `--sequence` return their image.
pub(crate) fn run(options: &Options) -> Option<Capture> {
    let logo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/src/assets/logo.json");
    let file = options.value("--file").map_or(logo, PathBuf::from);
    let json = std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    let animation =
        Arc::new(Animation::parse(&json).unwrap_or_else(|e| panic!("{}: {e}", file.display())));

    let mut glazed: Vec<String> = options
        .rest
        .windows(2)
        .filter(|a| a[0] == "--glass")
        .map(|a| a[1].clone())
        .collect();
    if glazed.is_empty() && !options.has("--file") {
        glazed = MARK.map(String::from).to_vec();
    }

    let gpu = device();
    let extent = options.extent(EXTENT);
    let mut window = (!options.headless).then(|| Window::new("orr lottie", 1920, 1080));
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
    if !options.headless {
        enable_reconstruction(&mut renderer);
    }
    let _workers = Workers::machine(renderer.loading());
    let (mount, mut frame) = mount_at(&mut renderer, PackSource::Memory(cook()), FIRST_FRAME);
    let studio = renderer
        .model(mount, AssetId::from_name(STUDIO))
        .expect("the studio");
    let scene = renderer
        .create_scene(&SceneDesc::default(), &SceneLightingSettings::default())
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    let kernel = PlayerKernel::new(&mut renderer).expect("player kernel");

    let middle = DVec3::Y * HEIGHT;
    let longer = animation.size().into_iter().fold(0.0, f64::max);
    frame += 1;
    let listed = [scene];
    let mut f = renderer
        .begin_frame(FrameDesc {
            time: fixed_time(frame),
            scenes: &listed,
            display: None,
        })
        .expect("begin frame");
    let mut writer = f.materials();
    let mut look = |like: &Material| Look::new(&mut writer, like).expect("look");
    let satin = look(&Material {
        base_color: [1.0; 3],
        specular_roughness: 0.28,
        ..Material::default()
    });
    let mut parts = vec![Part {
        layers: Vec::new(),
        look: satin,
        producers: [ProducerId(0), ProducerId(1)],
    }];
    if !glazed.is_empty() {
        let glass = look(&Material {
            specular_roughness: 0.0,
            specular_ior: 1.52,
            transmission_weight: 1.0,
            ..Material::default()
        });
        parts.push(Part {
            layers: glazed,
            look: glass,
            producers: [ProducerId(2), ProducerId(3)],
        });
    }
    let mut w = f.scene(scene).expect("scene writer");
    let group = w
        .create_transform_group(&TransformGroupDesc {
            count: 2,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: DVec3::ZERO,
        })
        .expect("transform group");
    let transforms = w.transforms(group, 0, 2).expect("transforms");
    transforms[0] = Affine3::IDENTITY.into();
    transforms[1] = Affine3::from_translation(middle.as_vec3()).into();
    w.add_instances(&InstancesDesc {
        model: studio,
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
    .expect("studio");
    for light in [
        // The key, over the camera's left shoulder.
        softbox(
            DVec3::new(-3.0, 3.2, 2.8),
            middle,
            [3.2, 3.2],
            [1.0, 0.96, 0.9],
            330.0,
        ),
        // Strips on both sides, which glass shows as lines along its edges.
        softbox(
            DVec3::new(-3.0, 1.6, -0.9),
            middle,
            [0.9, 3.0],
            [0.82, 0.9, 1.0],
            380.0,
        ),
        softbox(
            DVec3::new(4.4, 3.0, -0.9),
            middle,
            [1.3, 3.0],
            [0.6, 0.78, 1.0],
            380.0,
        ),
        // A rim over and behind.
        softbox(
            DVec3::new(0.2, 3.2, -1.7),
            middle,
            [4.0, 1.5],
            [0.8, 0.9, 1.0],
            380.0,
        ),
        // Behind the camera, where the front faces mirror it as the camera drifts past.
        softbox(
            DVec3::new(0.05, 1.3, 3.4),
            middle,
            [0.55, 2.4],
            [0.85, 0.92, 1.0],
            130.0,
        ),
        // The glow on the backdrop, from over the frame, where the camera looks.
        softbox(
            DVec3::new(2.0, 7.0, 2.5),
            DVec3::new(2.4, 1.2, f64::from(WALL)),
            [6.0, 2.5],
            [0.42, 0.62, 1.0],
            700.0,
        ),
    ] {
        w.add_light(&light).expect("softbox");
    }
    let mut player = Player::new(
        Arc::clone(&animation),
        PlayerDesc {
            parts,
            transform: (group, 1),
            kernel,
            scale: SIZE / longer,
            solid: Solid {
                depth: DEPTH * longer,
                bevel: BEVEL * longer,
                tolerance: TOLERANCE * longer,
            },
        },
    );
    player
        .write(&mut w, animation.frame_at(0.0, false))
        .expect("write the animation");
    drop(w);
    f.update_scenes(&mut |c| player.record(c).expect("record the animation"))
        .expect("update scenes");
    f.end().expect("end frame");
    options.wait_for_paths(&mut renderer);

    let target = options.headless.then(|| {
        let [w, h] = extent;
        gpu.create_texture(
            &TextureDesc::d2(
                Format::Rgba8Unorm,
                w,
                h,
                TextureUsage::STORAGE | TextureUsage::SAMPLED,
            ),
            TextureMemory::Dedicated,
            "lottie target",
        )
        .expect("headless target")
    });
    let lighting = ViewLighting {
        max_bounces: 12,
        dielectric_depth: 16,
        reference: options.headless.then(|| ReferenceSettings {
            photons: 1 << 18,
            ..ReferenceSettings::default()
        }),
        ..ViewLighting::default()
    };
    let output = ViewOutput {
        exposure: Exposure::Manual { ev100: EV100 },
        ..ViewOutput::default()
    };
    // The average of an open shutter holds the blur that the lens would add to one frame.
    let lens = if options.headless {
        Lens {
            shutter: 0.0,
            ..Lens::default()
        }
    } else {
        Lens::default()
    };
    let mut average = Accumulator::new(gpu, desc.frames_in_flight, 0, AccumulatedImage::Mean)
        .expect("accumulator");

    let length = animation.duration() + REST;
    let sequence = options.value("--sequence").map(PathBuf::from);
    let rate = animation.frame_rate();
    let at = number(
        options,
        "--at",
        if sequence.is_some() {
            0.0
        } else {
            animation.duration()
        },
    );
    let first = (at * rate).round() as u64;
    let images = if sequence.is_some() {
        (number(options, "--seconds", length - at) * rate).round() as u64
    } else {
        1
    };
    let samples = number(options, "--samples", SAMPLES as f64) as u64;
    let frames = options
        .headless
        .then_some(images * samples)
        .or(options.frames);
    let mut captured = None;
    let started = Instant::now();
    let (mut previous, mut played) = (0.0, 0.0);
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
        let (image, sample) = (i / samples, i % samples);
        // Headless runs step a fixed clock, so they repeat exactly.
        let clock = if options.headless {
            fixed_time(i).absolute
        } else {
            started.elapsed().as_secs_f64()
        };
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + clock,
            delta: (clock - previous) as f32,
        };
        previous = clock;
        let seconds = if options.headless {
            let open = SHUTTER * (sample as f64 + 0.5) / samples as f64;
            let start = if sequence.is_some() {
                (first + image) as f64
            } else {
                at * rate
            };
            (start + open) / rate
        } else {
            clock % length
        };
        let jumped = seconds < played;
        played = seconds;
        if sample == 0 && options.headless {
            average.restart(0);
        }

        let mut f = renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
        let id = f.id();
        let (extent, target) = match (&target, f.display()) {
            (Some(t), _) => (extent, ViewTarget::Texture(t)),
            (None, Some((_, extent))) => (extent, ViewTarget::Display),
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        if jumped {
            player.cut();
        }
        let mut w = f.scene(scene).expect("scene writer");
        player
            .write(&mut w, animation.frame_at(seconds, false))
            .expect("write the animation");
        drop(w);
        let yaw = YAW + DRIFT * seconds;
        let out = DVec3::new(
            yaw.sin() * PITCH.cos(),
            PITCH.sin(),
            yaw.cos() * PITCH.cos(),
        );
        let position = middle + out * DISTANCE;
        let shot = options.headless && sample + 1 == samples;
        let view = LitView {
            scene,
            history,
            position,
            rotation: view::look_at_quat(position.as_vec3(), middle.as_vec3(), Vec3::Y).inverse(),
            projection: Projection {
                fov_y: FOV_Y,
                near: 0.05,
            },
            lens,
            camera_cut: jumped,
            not_rendering_scene: false,
            screenshot: shot.then_some(ScreenshotRequest::Display { include_ui: false }),
            texture_filter: TextureFilter::Hardware,
            target,
        };
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c| player.record(c).expect("record the animation"))
            .expect("update scenes");
        let mut accumulate = average.hook(id, extent, false).expect("accumulate hook");
        let mut hooks = ViewHooks {
            scene_referred: options
                .headless
                .then_some(&mut accumulate as &mut dyn FnMut(&mut HookPass<'_, '_>)),
            ..ViewHooks::default()
        };
        f.render_view(&view, &lighting, &output, &mut hooks)
            .expect("render view");
        let point = f.end().expect("end frame");
        last = Some((id, point));
        if shot {
            gpu.queue(QueueKind::Render)
                .expect("render queue")
                .wait(point, Duration::from_secs(60))
                .expect("wait");
            for shot in renderer.screenshots(history, id) {
                let c = Capture::from_screenshot(&shot);
                match &sequence {
                    Some(dir) => {
                        std::fs::create_dir_all(dir)
                            .unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
                        c.save_png(&dir.join(format!("{:04}.png", first + image)));
                    }
                    None => captured = Some(c),
                }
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
    drop(average);
    drop(target);
    drop(display);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    captured
}
