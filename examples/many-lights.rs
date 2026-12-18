//! A square at night lit by 304 local lights (160 lamps along its streets, 32 spotlights on
//! its buildings and 112 lit windows) and 16 glowing signs, under a moon and two faint
//! colored skies. Each frame traces one path per pixel. Next-event estimation draws its
//! candidates from where the frames before found their light: the scene's light selection
//! follows the lights that reached the view's pixels, and each screen tile also draws from
//! the lights its own pixels found. The camera orbits the square.
//!
//! `many-lights [--still] [--power] [--light-reuse] [--reuse-neighbors N] [--reuse-visibility]
//! [--candidates N] [--stage-passes] [--extent WxH] [--frames N] [--headless] [--out file.png]`.
//! `--power` selects lights by emitted power alone, without the feedback. `--light-reuse` has the
//! first vertices reuse light samples across pixels and frames (`ViewLighting::light_reuse`),
//! with `N` spatial neighbors and its visibility rays as asked, and `--candidates N` sets how many
//! light candidates the first vertices draw, afresh or into their reservoirs. `--stage-passes`
//! times each light reuse kernel in a pass of its own; the last frame's GPU pass times are logged.
//! Headless runs keep the camera still, render 480 x 270 unless `--extent` says, for 120 frames
//! unless told otherwise, and write the last frame as a PNG.

use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::gpu::{Format, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint};
use orr::lighting::{LightReuse, SceneLightingSettings, ViewLighting};
use orr::math::camera::rh::view;
use orr::math::{Affine3, DVec3, Vec3};
use orr::output::{Display, DisplayRequest, ScreenshotRequest, ViewOutput};
use orr::pack::material::Material;
use orr::pack::{AssetId, Target};
use orr::scene::{
    DirectionalLight, DiscProfile, FrameTime, GroupKind, GroupWriter, InstanceFlags, InstancesDesc,
    Lens, Light, PackSource, Projection, RendererDesc, SceneDesc, Shaping, TextureFilter,
    TransformGroupDesc,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_cook::{ArchiveSpec, AssetSpec, Manifest, MeshSettings, Source};
use orr_examples::mesh::MeshBuilder;
use orr_examples::perf::Perf;
use orr_examples::window::Window;
use orr_examples::{
    Capture, Options, Workers, assert_clean, device, fixed_time, init_logging, mount_at,
};

const TOWN: &str = "town";

const HEADLESS_EXTENT: [u32; 2] = [480, 270];
const HEADLESS_FRAMES: u64 = 120;
/// The frame id the scene is created in, after the pack has mounted.
const FIRST_FRAME: u64 = 500;
const FOV_Y: f32 = 0.9;
const TARGET: Vec3 = Vec3::new(0.0, 1.5, 0.0);
/// Meters. At 16:9 all the buildings stay in the frame at every angle.
const ORBIT_RADIUS: f32 = 36.0;
/// Radians per second.
const ORBIT_RATE: f64 = 0.1;
/// Where a still camera stands on the orbit, radians.
const STILL_ANGLE: f64 = 0.7;

/// Buildings per side of the square, their spacing and footprint, m.
const BLOCKS: i32 = 4;
const BLOCK_SPACING: f32 = 9.0;
const BLOCK_SIZE: f32 = 5.0;
/// Street lamps per side of each street.
const LAMPS: i32 = 16;
const LAMP_HEIGHT: f32 = 3.2;
/// Glowing sign materials, cycled across the blocks: each block has one sign on one face.
const SIGNS: usize = 4;

fn main() {
    init_logging();
    let options = Options::from_args();
    if let Some(c) = run(&options) {
        let path = options.out_path("many-lights");
        c.save_png(&path);
        log::info!("wrote {}", path.display());
    }
    assert_clean();
}

/// The center of building `(i, j)` on the ground.
fn block(i: i32, j: i32) -> Vec3 {
    let offset = (BLOCKS - 1) as f32 * 0.5;
    Vec3::new(
        (i as f32 - offset) * BLOCK_SPACING,
        0.0,
        (j as f32 - offset) * BLOCK_SPACING,
    )
}

/// The height of building `(i, j)`, m.
fn block_height(i: i32, j: i32) -> f32 {
    4.0 + ((i * 7 + j * 3) % 5) as f32 * 1.5
}

/// A lamp color from a warm to a cool white by `t` in [0, 1].
fn lamp_color(t: f32) -> Vec3 {
    orr_examples::rec2020(Vec3::new(1.0, 0.72, 0.42).lerp(Vec3::new(0.8, 0.9, 1.0), t))
}

/// Every local light of the square: sphere lamps along the streets, spotlights on the
/// buildings and rect windows.
fn lights() -> Vec<Light> {
    let mut lights = Vec::new();
    let half = BLOCKS as f32 * BLOCK_SPACING * 0.5;
    for street in 0..=BLOCKS {
        let at = (street as f32 - BLOCKS as f32 * 0.5) * BLOCK_SPACING;
        for k in 0..LAMPS {
            let along = -half + (k as f32 + 0.5) * 2.0 * half / LAMPS as f32;
            let t = ((street * 5 + k * 3) % 7) as f32 / 6.0;
            for p in [
                Vec3::new(at, LAMP_HEIGHT, along),
                Vec3::new(along, LAMP_HEIGHT, at),
            ] {
                lights.push(Light::Sphere {
                    position: p.as_dvec3(),
                    radius: 0.12,
                    intensity: lamp_color(t) * 220.0,
                    shaping: None,
                    shadows: true,
                });
            }
        }
    }
    for i in 0..BLOCKS {
        for j in 0..BLOCKS {
            let c = block(i, j);
            let h = block_height(i, j);
            let s = BLOCK_SIZE * 0.5 + 0.6;
            for (k, d) in [Vec3::X, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Z]
                .into_iter()
                .enumerate()
            {
                if (i + j + k as i32) % 2 == 0 {
                    lights.push(Light::Sphere {
                        position: (c + d * s + Vec3::Y * 0.3).as_dvec3(),
                        radius: 0.08,
                        intensity: lamp_color(0.3) * 900.0,
                        shaping: Some(Shaping {
                            axis: (Vec3::Y * 2.0 - d).normalize(),
                            cone_angle: 0.4,
                            cone_softness: 0.375,
                            focus: 0.0,
                            focus_tint: Vec3::ZERO,
                        }),
                        shadows: true,
                    });
                }
                let up = Vec3::Y;
                let across = up.cross(d);
                let face = c + d * (BLOCK_SIZE * 0.5 + 0.02);
                for floor in 1..=((h / 2.5) as i32).min(2) {
                    lights.push(Light::Rect {
                        center: (face + up * (floor as f32 * 2.3)).as_dvec3(),
                        edge_x: across * 1.4,
                        edge_y: up * 0.9,
                        luminance: lamp_color(((i + 2 * j + floor) % 3) as f32 / 2.0) * 35.0,
                        shaping: None,
                        shadows: true,
                    });
                }
            }
        }
    }
    lights
}

/// The moon and two faint skies of colored light.
fn directional_lights() -> [DirectionalLight; 3] {
    [
        DirectionalLight {
            direction_to_light: Vec3::new(0.3, 0.6, -0.74).normalize(),
            illuminance: orr_examples::rec2020([0.25, 0.26, 0.3]),
            angular_radius: 0.0045,
            disc: DiscProfile::Uniform,
        },
        DirectionalLight {
            direction_to_light: Vec3::new(-0.5, 0.3, 0.8).normalize(),
            illuminance: orr_examples::rec2020([0.02, 0.03, 0.08]),
            angular_radius: 0.3,
            disc: DiscProfile::Uniform,
        },
        DirectionalLight {
            direction_to_light: Vec3::new(0.8, 0.2, 0.4).normalize(),
            illuminance: orr_examples::rec2020([0.06, 0.03, 0.02]),
            angular_radius: 0.3,
            disc: DiscProfile::Uniform,
        },
    ]
}

/// Runs the example; headless runs and runs with `--out` return their last frame.
pub(crate) fn run(options: &Options) -> Option<Capture> {
    let gpu = device();
    let mut window = (!options.headless).then(|| Window::new("orr many-lights", 1920, 1080));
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
    let _workers = Workers::machine(renderer.loading());

    let (mount, mut frame) = mount_at(&mut renderer, PackSource::Memory(cook()), FIRST_FRAME);

    let power = options.has("--power");
    let defaults = ViewLighting::default();
    let reuse = LightReuse::default();
    let candidates = options
        .value("--candidates")
        .map(|n| n.parse().expect("--candidates N"));
    let lighting = ViewLighting {
        local_light_share: if power { 0.0 } else { 0.5 },
        light_reuse: options.has("--light-reuse").then(|| LightReuse {
            candidates: candidates.unwrap_or(reuse.candidates),
            neighbors: options
                .value("--reuse-neighbors")
                .map_or(reuse.neighbors, |n| n.parse().expect("--reuse-neighbors N")),
            visibility: options.has("--reuse-visibility"),
            ..reuse
        }),
        stage_passes: options.has("--stage-passes"),
        primary_di_candidates: candidates.unwrap_or(defaults.primary_di_candidates),
        ..defaults
    };
    let local = lights();
    let directional = directional_lights();
    let scene = renderer
        .create_scene(
            &SceneDesc {
                global_instances: 4,
                ..SceneDesc::default()
            },
            &SceneLightingSettings {
                feedback_share: if power { 0.0 } else { 0.5 },
                ..SceneLightingSettings::default()
            },
        )
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);
    let model = renderer
        .model(mount, AssetId::from_name(TOWN))
        .expect("town model");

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
    for light in directional.into_iter().map(Light::Directional).chain(local) {
        w.add_light(&light).expect("light");
    }
    drop(w);
    f.end().expect("end frame");

    let headless_target = options.headless.then(|| {
        let [w, h] = options.extent(HEADLESS_EXTENT);
        gpu.create_texture(
            &TextureDesc::d2(
                Format::Rgba8Unorm,
                w,
                h,
                TextureUsage::STORAGE | TextureUsage::SAMPLED,
            ),
            TextureMemory::Dedicated,
            "many-lights target",
        )
        .expect("headless target")
    });
    let capture = options.headless || options.out.is_some();
    let still = options.headless || options.has("--still");
    let frames = options
        .frames
        .or_else(|| options.headless.then_some(HEADLESS_FRAMES));
    let started = Instant::now();
    let mut previous = 0.0;
    let mut perf = Perf::default();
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
        // The pass times of the run's frames, of which only the GPU's measure anything headless.
        if final_frame {
            log::info!("last readout:\n{}", perf.all_figures());
        }
        // Headless runs step a fixed clock, so they repeat exactly.
        let t = if options.headless {
            fixed_time(i).absolute
        } else {
            started.elapsed().as_secs_f64()
        };
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + t,
            delta: (t - previous) as f32,
        };
        perf.add(f64::from(time.delta), renderer.stats());
        previous = t;
        let angle = if still {
            STILL_ANGLE
        } else {
            STILL_ANGLE + t * ORBIT_RATE
        };
        let eye = TARGET
            + Vec3::new(
                angle.sin() as f32 * ORBIT_RADIUS,
                4.5,
                angle.cos() as f32 * ORBIT_RADIUS,
            );

        let mut f = renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
        let id = f.id();
        let target = match (&headless_target, f.display()) {
            (Some(t), _) => ViewTarget::Texture(t),
            (None, Some(_)) => ViewTarget::Display,
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        f.render_view(
            &LitView {
                scene,
                history,
                position: eye.as_dvec3(),
                rotation: view::look_at_quat(eye, TARGET, Vec3::Y).inverse(),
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
                target,
            },
            &lighting,
            &ViewOutput::default(),
            &mut ViewHooks::default(),
        )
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
    drop(headless_target);
    drop(display);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    captured
}

/// The ground, the buildings, the lamp posts and the signs, cooked into an in-memory pack.
fn cook() -> Arc<[u8]> {
    let ground = Material {
        base_color: orr_examples::rec2020([0.35, 0.34, 0.32]).to_array(),
        specular_roughness: 0.55,
        ..Material::default()
    };
    let wall = Material {
        base_color: orr_examples::rec2020([0.6, 0.55, 0.5]).to_array(),
        specular_roughness: 0.8,
        ..Material::default()
    };
    let post = Material {
        base_color: orr_examples::rec2020([0.1, 0.1, 0.11]).to_array(),
        metalness: 1.0,
        specular_roughness: 0.35,
        ..Material::default()
    };
    let sign = |color: [f32; 3]| Material {
        base_color: [0.05, 0.05, 0.05],
        emission_color: orr_examples::rec2020(color).to_array(),
        emission_luminance: 60.0,
        ..Material::default()
    };
    let signs = [
        sign([1.0, 0.2, 0.3]),
        sign([0.2, 0.6, 1.0]),
        sign([0.3, 1.0, 0.4]),
        sign([1.0, 0.7, 0.1]),
    ];

    let mut town = MeshBuilder::default();
    let h = 60.0;
    town.quad(
        0,
        [
            Vec3::new(-h, 0.0, h),
            Vec3::new(h, 0.0, h),
            Vec3::new(h, 0.0, -h),
            Vec3::new(-h, 0.0, -h),
        ],
        32,
    );
    for i in 0..BLOCKS {
        for j in 0..BLOCKS {
            let c = block(i, j);
            let s = Vec3::new(BLOCK_SIZE * 0.5, 0.0, BLOCK_SIZE * 0.5);
            town.cuboid(1, c - s, c + s + Vec3::Y * block_height(i, j), 4);
            let d = [Vec3::X, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Z][((i + j) % 4) as usize];
            let across = Vec3::Y.cross(d) * 0.9;
            let face = c + d * (BLOCK_SIZE * 0.5 + 0.03) + Vec3::Y * 1.2;
            town.quad(
                3 + ((i * BLOCKS + j) as usize % SIGNS),
                [
                    face - across,
                    face + across,
                    face + across + Vec3::Y * 0.5,
                    face - across + Vec3::Y * 0.5,
                ],
                1,
            );
        }
    }
    for light in lights() {
        if let Light::Sphere {
            position,
            shaping: None,
            ..
        } = light
        {
            let p = position.as_vec3();
            town.cuboid(
                2,
                Vec3::new(p.x - 0.05, 0.0, p.z - 0.05),
                Vec3::new(p.x + 0.05, p.y - 0.15, p.z + 0.05),
                1,
            );
        }
    }
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![AssetSpec {
                name: TOWN.into(),
                source: Source::Mesh {
                    mesh: town.finish(),
                    materials: [vec![ground, wall, post], signs.to_vec()].concat(),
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
