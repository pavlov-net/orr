//! A USD stage whose bodies, colliders, joints and materials are UsdPhysics prims, cooked with the
//! rest of it and moved by Jolt through `orr_jolt`: balls fall on a wall of crates, a lantern
//! swings on its chain, a motor turns a bar, and a bridge breaks under a weight. The stage is
//! `examples/usd/playground.usda`. A cloth made here hangs from the arm that turns with the bar, in
//! front of a mirror. A character, `examples/usd/walker.usda`, walks in a circle by its clip until
//! a ball knocks it over, and falls as a ragdoll. Its clothes, `examples/usd/clothes.usda`, are
//! cloth that follows its skeleton, and Jolt moves its hair on the GPU. Each frame
//! steps the world at a fixed rate and writes the bodies that moved, blended between the last two
//! steps, so ray reconstruction and motion blur have their motion. The threads that run orr's
//! loading jobs also build the collision shapes and help with the steps. A world as small as this
//! one would do without the help.
//!
//! `physics [--setting yard|fog|dusk|smoke] [--shapes] [--photons N] [--extent WxH] [--frames N]
//! [--headless] [--out file.png]`: `--setting` picks the air, the light and where the camera starts: a
//! clear `yard`, dense `fog` with a low sun behind it, fog at `dusk` under a lamp, or `smoke` and
//! sparks around the character. `--shapes` starts with what Jolt collides and its joints drawn over
//! the view, and `--photons` sets the caustic photons each frame. Headless runs render 480 x 270 for
//! 90 frames unless told otherwise and write the last frame as a PNG. `--record FILE` writes a film
//! (`orr_examples::film` describes its flags), `--extent WxH` in size. In the clear yard both throw a
//! ball at the character from the first frame.
//!
//! In a windowed run Space throws a ball at the middle of the view, dragging with the left mouse
//! button pulls what it picks up along on a spring, C draws or hides the collision shapes, R starts
//! over, WASD moves, Q and E sink and rise, shift moves faster and dragging with the right mouse
//! button looks around.

use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::gpu::{
    Device, Format, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint,
};
use orr::lighting::{SceneLightingSettings, ViewLighting};
use orr::math::{DVec3, Vec2, Vec3};
use orr::output::{DisplayRequest, HookPass, ScreenshotRequest, Srgb8Image, UiPass, ViewOutput};
use orr::pack::names::{self, ModelName};
use orr::pack::{Archive, AssetId, Target};
use orr::scene::{
    FrameTime, InstanceFlags, JobResult, Lens, Light, Loading, MaterialId, MountId, Opacity,
    PackSource, PartitionRef, ProducerId, Projection, RendererDesc, SceneCompute, SceneDesc,
    SceneWriter, Shaping, TextureFilter, TransparencyPass, Urgency,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_animation::PoseKernels;
use orr_atmosphere::presets::solar_disc;
use orr_atmosphere::{Atmosphere, AtmosphereState, HeightFog};
use orr_cook::{ArchiveSpec, AssetSpec, Manifest, Source, Subdivision, UsdSettings};
use orr_examples::film::Film;
use orr_examples::fly::Camera;
use orr_examples::linked::KERNELS;
use orr_examples::mesh::MeshBuilder;
use orr_examples::overlay::Overlay;
use orr_examples::scene::direction;
use orr_examples::window::{KeyCode, Window};
use orr_examples::{
    Options, Workers, assert_clean, device, enable_reconstruction, fixed_time, mount_at, usd_dir,
};
use orr_jolt::jolt::{
    self, Bend, BodyId, BodySettings, DebugDrawSettings, Joint, JointAxis, Motion, MotionQuality,
    Real, Shape, SoftBodyConstraints, SoftBodyMesh, SoftBodySettings, SoftBodyVertex, Spawner,
    Spring, World, WorldSettings,
};
use orr_jolt::{
    Assembly, DebugPainter, HairKernels, PhysicsAsset, ShowDesc, ShowSoftBodyDesc, Shown,
    ShownSoftBody, Simulation, SimulationDesc, SoftBodyKernel, SoftBodySurface, SpawnDesc,
    SurfaceVertex,
};

#[path = "physics/clothes.rs"]
mod clothes;
#[path = "physics/smoke.rs"]
mod smoke;
#[path = "physics/walker.rs"]
mod walker;

use clothes::Clothes;
use smoke::Smoke;
use walker::{Walker, WalkerRig};

const STAGE: &str = "playground";
/// The prototypes of the stage's balls. Space throws more of them in turn.
const BALLS: [&str; 5] = ["Ball", "GlassBall", "CopperBall", "JadeBall", "PearlBall"];
/// The stage's body that the cloth hangs from.
const BAR: &str = "/World/Sweeper/Bar";

const HEADLESS_EXTENT: [u32; 2] = [480, 270];
/// How long a film is without `--frames`, in s.
const FILM_SECONDS: f64 = 10.0;
const HEADLESS_FRAMES: u64 = 90;
/// The frame id the first rendered frame follows, so headless runs repeat exactly.
const FIRST_FRAME: u64 = 60;
/// The color of the stage's ground, which the atmosphere's ground carries on to the horizon.
const GROUND_COLOR: [f32; 3] = [0.24, 0.22, 0.12];
/// Over the walker's circle, and its candela.
const LAMP: DVec3 = DVec3::new(0.1, 3.4, 3.0);
const LAMP_INTENSITY: f32 = 20_000.0;
/// m/s the keys move at, and balls fly at.
const WALK_SPEED: f32 = 3.0;
const THROW_SPEED: f32 = 14.0;
/// The most thrown balls. Another one takes the first away.
const MOST_THROWN: usize = 500;
/// Where a throw starts from in the space of the camera, if nothing is in the way: below the view,
/// so that the ball rises into it.
const HAND: Vec3 = Vec3::new(0.0, -1.2, -0.4);
/// m, of the stage's balls.
const BALL_RADIUS: f32 = 0.3;
/// m that a throw aims at most. Farther ones would leave the view at the top on their way.
const THROW_REACH: f32 = 15.0;
/// m from which things can be picked up.
const GRAB_REACH: f32 = 40.0;
/// What pulls a body that was picked up.
const GRAB_SPRING: Spring = Spring::Frequency {
    hertz: 2.0,
    damping: 1.0,
};
/// What draws the cloth.
const CLOTH: ProducerId = ProducerId(0);
/// m along each side of the cloth, and its vertices there.
const CLOTH_SIZE: f32 = 1.5;
const CLOTH_VERTICES: u32 = 31;
/// m that the image of the weave covers.
const WEAVE: f32 = 0.192;
/// kg/m2
const CLOTH_WEIGHT: f32 = 0.25;
/// Its upper left corner in the space of the bar, just inside the arm.
const CLOTH_CORNER: DVec3 = DVec3::new(0.2, 2.63, 0.0);
/// Solver iterations. With far fewer, balls stretch the cloth until they pass through it.
const CLOTH_ITERATIONS: u32 = 30;
/// 1/s, for the drag of the air. With less, a hard hit whirls the cloth around the arm for seconds.
const CLOTH_DAMPING: f32 = 0.5;
/// The most loading workers that help with a step.
const MOST_HELPERS: u16 = 4;

/// The air, the light and where the camera starts.
struct Setting {
    eye: Camera,
    /// The elevation and azimuth of the sun in degrees.
    sun: [f32; 2],
    fog: HeightFog,
    /// Whether a lamp hangs over the walker.
    lamp: bool,
    /// Whether there are smoke and sparks.
    smoke: bool,
    /// Whether headless runs throw a ball at the walker.
    throw: bool,
}

impl Setting {
    fn named(name: &str) -> Self {
        let yard = Self {
            eye: Camera::looking(
                "yard",
                Vec3::new(1.2, 3.0, 9.5),
                Vec3::new(0.6, 1.3, 0.0),
                45.0,
            ),
            // Low on the right.
            sun: [24.0, 108.0],
            // The haze over the fields.
            fog: HeightFog {
                density: 5e-4,
                falloff_height: 150.0,
                base_height: 0.0,
                albedo: Vec3::splat(0.98),
                droplet_diameter: 10.0,
            },
            lamp: false,
            smoke: false,
            throw: false,
        };
        let (near, walker) = (Vec3::new(1.2, 1.8, 7.6), Vec3::new(0.3, 1.0, 3.0));
        match name {
            "yard" => Self {
                throw: true,
                ..yard
            },
            // Toward the sun, which the trees and the crates cut into shafts.
            "fog" => Self {
                eye: Camera::looking(
                    "fog",
                    Vec3::new(-4.5, 1.7, 6.5),
                    Vec3::new(2.0, 1.6, 1.0),
                    50.0,
                ),
                sun: [14.0, 60.0],
                fog: HeightFog {
                    density: 0.05,
                    falloff_height: 6.0,
                    ..yard.fog
                },
                ..yard
            },
            "dusk" => Self {
                eye: Camera::looking("dusk", near, walker, 40.0),
                sun: [3.0, 60.0],
                fog: HeightFog {
                    density: 0.08,
                    falloff_height: 6.0,
                    ..yard.fog
                },
                lamp: true,
                ..yard
            },
            "smoke" => Self {
                eye: Camera::looking("smoke", near, walker, 40.0),
                lamp: true,
                smoke: true,
                ..yard
            },
            _ => panic!("--setting {name}: expected yard, fog, dusk or smoke"),
        }
    }
}

fn main() {
    let options = Options::from_args_or_record();
    if let Some(c) = run(&options) {
        options.save(&c, "physics");
    }
    assert_clean();
}

/// Runs the example; headless runs and runs with `--out` return their last frame.
pub(crate) fn run(options: &Options) -> Option<Srgb8Image> {
    let gpu = device();
    let setting = Setting::named(options.value("--setting").unwrap_or("yard"));
    let mut film = Film::new(options, FILM_SECONDS);
    let mut window = options
        .windowed()
        .then(|| Window::new("orr physics", 1920, 1080));
    let desc = RendererDesc {
        kernels: &KERNELS,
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
    if !options.headless {
        enable_reconstruction(&mut renderer);
    }
    let _workers = Workers::machine(renderer.loading());
    let pack = cook();
    let source = PackSource::Memory(Arc::clone(&pack));
    let (mount, mut frame) = mount_at(&mut renderer, source, FIRST_FRAME);
    let archive = Arc::new(Archive::from_memory(pack).expect("archive"));
    let loading = renderer.loading();
    let stages = [STAGE, walker::STAGE].map(|stage| load_physics(&archive, &loading, stage));
    let balls = BALLS.map(|ball| {
        let ball = ModelName::source(ball).entry(STAGE);
        load_physics(&archive, &loading, &ball)
    });
    let hair = {
        let (gpu, archive) = (gpu.clone(), Arc::clone(&archive));
        loading.spawn_result(move || walker::load_hair(&gpu, &archive))
    };
    let hair_kernels = HairKernels::new(&mut renderer).expect("hair kernels");
    let soft_bodies = SoftBodyKernel::new(&mut renderer).expect("soft body kernel");
    let kernels = PoseKernels::new(&mut renderer).expect("pose kernels");
    let mut smoke = setting.smoke.then(|| Smoke::new(gpu, &mut renderer));
    let [stage, character] = stages.map(|job| loaded(&loading, job));
    let balls = balls.map(|job| loaded(&loading, job));
    let hair = (loaded(&loading, hair), hair_kernels);

    let scene = renderer
        .create_scene(&SceneDesc::default(), &lighting_settings(options))
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);
    let atmosphere = Atmosphere {
        ground_albedo: orr_examples::rec2020(GROUND_COLOR),
        height_fog: Some(setting.fog),
        ..Atmosphere::earth(DVec3::ZERO, Vec3::Y)
    };
    let mut sky = AtmosphereState::new(gpu, &atmosphere, 0).expect("atmosphere");
    sky.skip_fades();

    // The stage without what its bodies carry, which follows the bodies instead.
    let mut layout = renderer
        .layout(mount, AssetId::from_name(&names::layout(STAGE)))
        .expect("the stage's layout");
    stage.leave_out_models(&renderer, &mut layout);
    let rig = WalkerRig::load(&renderer, mount);
    let clothes = Clothes::new(gpu, &renderer, mount, &archive);
    let cloth = Cloth::square(gpu, clothes.material());
    frame += 1;
    let listed = [scene];
    let mut f = renderer
        .begin_frame(FrameDesc {
            time: fixed_time(frame),
            scenes: &listed,
            display: None,
        })
        .expect("begin frame");
    let smoke_materials = setting.smoke.then(|| Smoke::materials(&mut f.materials()));
    let mut w = f.scene(scene).expect("scene writer");
    let walker = Walker::new(gpu, &mut w, scene, rig, character, clothes, hair);
    let mut playground = Playground::new(mount, stage, balls, cloth, walker, loading);
    for partition in 0..layout.partitions.len() {
        w.add_partition(&PartitionRef {
            layout: &layout,
            partition,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: f32::INFINITY,
            animation_range: 0.0,
            user_tag: 0,
            splat_nits: 200.0,
        })
        .expect("partition");
    }
    playground.start_over(&mut w);
    sky.set_lights(&[w
        .add_light(&Light::Directional(solar_disc(direction(setting.sun))))
        .expect("sun")]);
    if setting.lamp {
        w.add_light(&Light::Sphere {
            position: LAMP,
            radius: 0.05,
            intensity: orr_examples::rec2020([1.0, 0.78, 0.5]) * LAMP_INTENSITY,
            shaping: Some(Shaping {
                axis: Vec3::NEG_Y,
                cone_angle: 0.6,
                cone_softness: 0.3,
                focus: 0.0,
                focus_tint: Vec3::ZERO,
            }),
            shadows: true,
        })
        .expect("lamp");
    }
    if let Some(materials) = smoke_materials {
        Smoke::show(&mut w, materials);
    }
    w.set_environment(sky.data());
    w.set_medium(sky.data());
    drop(w);
    f.update_scenes(&mut |c| {
        playground.record(c, soft_bodies, &kernels);
        if let Some(smoke) = &mut smoke {
            smoke.record(c, 0.0);
        }
    })
    .expect("update scenes");
    f.end().expect("end frame");

    let headless_extent = options.extent(HEADLESS_EXTENT);
    let headless_target = options.headless.then(|| {
        let [w, h] = headless_extent;
        let usage = TextureUsage::STORAGE | TextureUsage::SAMPLED;
        gpu.create_texture(
            &TextureDesc::d2(Format::Rgba8Unorm, w, h, usage),
            TextureMemory::Dedicated,
            "physics target",
        )
        .expect("headless target")
    });
    let mut overlay = Overlay::new(desc.frames_in_flight);
    let mut painter = DebugPainter::new(gpu).expect("debug painter");
    let mut show_shapes = options.has("--shapes");
    let mut eye = setting.eye;
    let capture = options.headless || options.out.is_some();
    let frames = options.frame_count(film.as_ref(), HEADLESS_FRAMES);
    let started = Instant::now();
    let mut previous = 0.0;
    let mut was_dragging = false;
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
        let t = options.clock(film.as_ref(), i + 1, started);
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + t,
            delta: (t - previous) as f32,
        };
        previous = t;
        let (mut throw, mut start_over) = (false, false);
        if let Some(w) = window.as_mut() {
            eye.fly(w, WALK_SPEED, time.delta);
            for key in w.take_keys() {
                match key {
                    KeyCode::Space => throw = true,
                    KeyCode::KeyC => show_shapes = !show_shapes,
                    KeyCode::KeyR => start_over = true,
                    _ => {}
                }
            }
        }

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
        let extent = f.display().map(|(_, extent)| extent);
        let pointer = window.as_ref().and_then(Window::cursor);
        let dragging = window.as_ref().is_some_and(Window::dragging);
        if !dragging {
            playground.let_go();
        } else if let (Some(at), Some(extent)) = (pointer, extent) {
            let ray = eye.ray(at, extent);
            match was_dragging {
                false => playground.grab(&eye, ray),
                true => playground.pull(&eye, ray),
            }
        }
        was_dragging = dragging;

        let mut w = f.scene(scene).expect("scene writer");
        if start_over {
            playground.start_over(&mut w);
        }
        if throw {
            let way = playground.aim(&eye);
            playground.throw(&mut w, &eye, way);
        }
        let opens = match &film {
            Some(film) => film.starts(i),
            None => options.headless && i == 0,
        };
        if opens && setting.throw {
            let way = playground.walker.middle(&playground.simulation) - eye.position;
            playground.throw(&mut w, &eye, way.as_vec3());
        }
        playground.advance(&mut w, time.delta);
        drop(w);

        let id = f.id();
        let (extent, target) = match (&headless_target, f.display()) {
            (Some(t), _) => (headless_extent, ViewTarget::Texture(t)),
            (None, Some((_, extent))) => (extent, ViewTarget::Display),
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        if !options.headless {
            overlay.layout(extent, time, &playground.readout());
        }
        let view = LitView {
            scene,
            history,
            position: eye.position,
            rotation: eye.rotation(),
            projection: Projection {
                fov_y: eye.fov_y,
                near: 0.05,
            },
            lens: Lens::default(),
            camera_cut: false,
            not_rendering_scene: false,
            screenshot: (capture && final_frame).then_some(ScreenshotRequest::Display {
                include_ui: !options.headless,
            }),
            texture_filter: TextureFilter::Hardware,
            target,
        };
        let (lighting, output) = (ViewLighting::default(), ViewOutput::default());
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c| {
            sky.record(c, &[]).expect("sky passes");
            playground.record(c, soft_bodies, &kernels);
            if let Some(smoke) = &mut smoke {
                smoke.record(c, t as f32);
            }
        })
        .expect("update scenes");
        if show_shapes {
            let settings = DebugDrawSettings {
                joints: true,
                ..DebugDrawSettings::default()
            };
            painter
                .draw(&mut f, &view, &mut playground.simulation, &settings)
                .expect("shapes");
        }
        let mut draw_shapes = |pass: &mut HookPass<'_, '_>| painter.overlay(pass);
        let spring = playground.spring().and_then(|ends| {
            let [from, to] = ends.map(|end| eye.pixel(end, extent));
            Some([from?, to?])
        });
        let mut ui = |pass: &mut UiPass<'_, '_>| {
            match &mut film {
                Some(film) => film.paint(pass, id),
                None => overlay.paint(pass, id),
            }
            if let Some(ends) = spring {
                overlay.paint_line(pass, id, ends);
            }
        };
        let mut draw_sparks = |pass: &mut TransparencyPass<'_, '_>, lighting| {
            if let Some(smoke) = &smoke {
                smoke.draw(pass, lighting);
            }
        };
        let mut hooks = ViewHooks {
            transparency: setting.smoke.then_some(&mut draw_sparks as _),
            display_linear: show_shapes.then_some(&mut draw_shapes as _),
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
    if let Some(film) = film {
        film.finish(&mut renderer, display.take().expect("the film's display"));
    }
    let captured = last
        .filter(|_| capture)
        .and_then(|(id, _)| renderer.screenshots(history, id).pop())
        .map(|shot| shot.srgb8());
    drop(playground);
    drop(painter);
    drop(overlay);
    drop(headless_target);
    drop(sky);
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

/// Loads the physics entry of `name` on another thread.
fn load_physics(
    archive: &Arc<Archive>,
    loading: &Loading,
    name: &str,
) -> JobResult<Result<PhysicsAsset, orr_jolt::Error>> {
    let id = AssetId::from_name(&names::physics(name));
    let archive = Arc::clone(archive);
    loading.spawn_result(move || PhysicsAsset::load(&archive, id))
}

/// What `job` loaded.
fn loaded<T>(loading: &Loading, job: JobResult<Result<T, orr_jolt::Error>>) -> Arc<T> {
    job.wait(loading);
    let loaded = job.take().expect("a finished job").expect("no panic");
    Arc::new(loaded.expect("physics"))
}

/// What soft bodies of cloth are made of.
struct Cloth {
    mesh: SoftBodyMesh,
    surface: Arc<SoftBodySurface>,
    material: MaterialId,
}

/// One of them in the world.
struct Hung {
    body: BodyId,
    shown: ShownSoftBody,
}

impl Cloth {
    /// `mesh` is made of `vertices`, which have `uvs`, and of `triangles`.
    fn new(
        gpu: &Device,
        mesh: SoftBodyMesh,
        vertices: &[SoftBodyVertex],
        uvs: &[Vec2],
        triangles: &[[u32; 3]],
        material: MaterialId,
    ) -> Self {
        let corners = (0..)
            .zip(uvs)
            .map(|(vertex, &uv)| SurfaceVertex { vertex, uv });
        let corners = corners.collect::<Vec<_>>();
        let surface = SoftBodySurface::new(gpu, vertices, &corners, triangles);
        Self {
            mesh,
            surface: Arc::new(surface.expect("the cloth's surface")),
            material,
        }
    }

    /// A square, which hangs down from its first row of vertices.
    fn square(gpu: &Device, material: MaterialId) -> Self {
        let corners = [Vec3::X, Vec3::ZERO, Vec3::NEG_Y, Vec3::new(1.0, -1.0, 0.0)];
        let mut mesh = MeshBuilder::default();
        mesh.quad(0, corners.map(|at| at * CLOTH_SIZE), CLOTH_VERTICES - 1);
        let mesh = mesh.finish();
        let count = mesh.positions.len() as f32;
        let inverse_mass = count / (CLOTH_WEIGHT * CLOTH_SIZE * CLOTH_SIZE);
        let body = mesh.positions.iter();
        let body = body.map(|&at| SoftBodyVertex::new(at, inverse_mass));
        let body = body.collect::<Vec<_>>();
        let (triangles, _) = mesh.indices.as_chunks();
        let constraints = SoftBodyConstraints {
            stretch_compliance: 1e-5,
            shear_compliance: 1e-4,
            bend: Bend::Distance(1e-2),
            volumes: &[],
        };
        let cloth = SoftBodyMesh::new(&body, triangles, constraints).expect("a cloth");
        let uvs = mesh.uvs.expect("uvs").into_iter();
        let uvs = uvs.map(|uv| uv * CLOTH_SIZE / WEAVE).collect::<Vec<_>>();
        Self::new(gpu, cloth, &body, &uvs, triangles, material)
    }

    /// Has `producer` draw `body`, which is made of it.
    fn show(
        &self,
        w: &mut SceneWriter<'_>,
        simulation: &mut Simulation,
        body: BodyId,
        producer: ProducerId,
    ) -> Hung {
        let desc = ShowSoftBodyDesc {
            producer,
            surface: &self.surface,
            material: self.material,
            opacity: Opacity::Opaque,
            anchor: DVec3::ZERO,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            user_tag: 0,
        };
        let shown = simulation.show_soft_body(w, &body, &desc);
        let shown = shown.expect("a cloth");
        Hung { body, shown }
    }
}

impl Hung {
    fn take_down(self, w: &mut SceneWriter<'_>, simulation: &mut Simulation) {
        let hidden = simulation.hide_soft_body(w, self.shown);
        hidden.expect("a cloth");
        simulation.remove_body(&self.body);
    }
}

/// The simulated stage, the walker and the balls thrown at them.
struct Playground {
    simulation: Simulation,
    /// Holds the models.
    mount: MountId,
    stage: Arc<PhysicsAsset>,
    balls: [Arc<PhysicsAsset>; BALLS.len()],
    /// Which of them Space throws next.
    next_ball: usize,
    /// What is in the world: the stage, then the balls.
    placed: Vec<(Assembly, Shown)>,
    cloth: Cloth,
    hanging: Option<Hung>,
    walker: Walker,
    held: Option<Held>,
    /// Joints that broke since it started over.
    broken: usize,
}

/// A body that the pointer picked up.
struct Held {
    body: BodyId,
    /// Where, in the space of the body.
    at: Vec3,
    /// How far from the eye.
    distance: f32,
    /// The other end of the spring. It has no shape, so nothing touches it.
    anchor: BodyId,
}

impl Playground {
    fn new(
        mount: MountId,
        stage: Arc<PhysicsAsset>,
        balls: [Arc<PhysicsAsset>; BALLS.len()],
        cloth: Cloth,
        walker: Walker,
        loading: Arc<Loading>,
    ) -> Self {
        let spawner = Spawner::new(move |task| loading.spawn_joining(Urgency::Needed, task));
        let mut world = World::with_settings(WorldSettings {
            workers: jolt::Workers::Pool {
                spawner,
                max_tasks: MOST_HELPERS,
            },
            ..WorldSettings::default()
        })
        .expect("world");
        let gravity = stage.info().worlds[0].gravity;
        world.set_gravity(gravity).expect("gravity");
        Self {
            simulation: Simulation::new(world, SimulationDesc::default()),
            mount,
            stage,
            balls,
            next_ball: 0,
            placed: Vec::new(),
            cloth,
            hanging: None,
            walker,
            held: None,
            broken: 0,
        }
    }

    /// Adds a copy of `asset` at `position`.
    fn place(&mut self, w: &mut SceneWriter<'_>, asset: &Arc<PhysicsAsset>, position: DVec3) {
        let desc = SpawnDesc {
            position,
            ..SpawnDesc::default()
        };
        let assembly = self.simulation.spawn(asset, &desc).expect("bodies");
        let show = ShowDesc {
            mount: self.mount,
            anchor: DVec3::ZERO,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: f32::INFINITY,
            user_tag: 0,
        };
        let shown = self.simulation.show(w, [&assembly], &show).expect("models");
        self.placed.push((assembly, shown));
    }

    fn remove(&mut self, w: &mut SceneWriter<'_>, index: usize) {
        let (assembly, shown) = self.placed.remove(index);
        self.simulation.hide(w, shown);
        self.simulation.despawn(assembly);
        self.let_go_of_gone();
    }

    /// Hangs the cloth from the stage's bar.
    fn hang_cloth(&mut self, w: &mut SceneWriter<'_>) {
        let mut bodies = self.stage.info().bodies.iter();
        let bar = bodies.position(|body| body.name == BAR).expect("the bar");
        let (stage, _) = &self.placed[0];
        let bar = stage.body(bar as u32).expect("the bar's body").clone();
        let (position, _) = self.simulation.pose(&bar);
        let settings = SoftBodySettings {
            iterations: CLOTH_ITERATIONS,
            linear_damping: CLOTH_DAMPING,
            ..SoftBodySettings::new(real(position + CLOTH_CORNER))
        };
        let world = self.simulation.world_mut();
        let cloth = world.add_soft_body(&self.cloth.mesh, settings);
        let cloth = cloth.expect("the cloth's body");
        // Otherwise a cloth thrown over the arm would stay up there.
        self.simulation.pass_through(&cloth, [&bar]);
        let row = (0..CLOTH_VERTICES).collect::<Vec<_>>();
        self.simulation.attach(&cloth, &row, &bar);
        let shown = self.cloth.show(w, &mut self.simulation, cloth, CLOTH);
        self.hanging = Some(shown);
    }

    /// Puts everything back where the stage has it, without the balls thrown since.
    fn start_over(&mut self, w: &mut SceneWriter<'_>) {
        if let Some(cloth) = self.hanging.take() {
            cloth.take_down(w, &mut self.simulation);
        }
        for index in (0..self.placed.len()).rev() {
            self.remove(w, index);
        }
        self.place(w, &Arc::clone(&self.stage), DVec3::ZERO);
        self.hang_cloth(w);
        self.walker.start_over(w, &mut self.simulation);
        self.let_go_of_gone();
        self.simulation.world_mut().optimize_broad_phase();
        self.next_ball = 0;
        self.broken = 0;
    }

    /// From `eye` to what the middle of its view shows.
    fn aim(&self, eye: &Camera) -> Vec3 {
        let forward = eye.rotation() * Vec3::NEG_Z;
        let query = self.simulation.world().query();
        let seen = query.cast_ray(real(eye.position), forward * THROW_REACH);
        let distance = THROW_REACH * seen.map_or(1.0, |hit| hit.fraction);
        // Not at the eye itself, which can be inside of something.
        forward * distance.max(1.0)
    }

    /// Throws a ball from below the view of `eye`, to where it is `way` from the eye.
    fn throw(&mut self, w: &mut SceneWriter<'_>, eye: &Camera, way: Vec3) {
        if self.placed.len() > MOST_THROWN {
            self.remove(w, 1);
        }
        let world = self.simulation.world();
        let origin = real(eye.position);
        let ball = Shape::sphere(BALL_RADIUS).expect("a ball");
        let hand = eye.rotation() * HAND;
        let blocked = world.query().cast_shape(&ball, origin, hand);
        let from = hand * blocked.map_or(1.0, |hit| hit.fraction);
        let way = way - from;
        let seconds = way.length() / THROW_SPEED;
        let velocity = way / seconds - 0.5 * seconds * self.stage.info().worlds[0].gravity;

        let from = eye.position + from.as_dvec3();
        let ball = Arc::clone(&self.balls[self.next_ball]);
        self.next_ball = (self.next_ball + 1) % self.balls.len();
        self.place(w, &ball, from);
        let (ball, _) = self.placed.last().expect("just placed");
        let body = ball.body(0).expect("the ball's body");
        let world = self.simulation.world_mut();
        world.set_linear_velocity(body, velocity).expect("a throw");
        // Otherwise it would get into the walker's clothes before it touches the walker.
        world
            .set_motion_quality(body, MotionQuality::LinearCast)
            .expect("a throw");
    }

    /// Picks up what is along `ray`, if it can move. Reaches through soft bodies, which joints don't
    /// hold.
    fn grab(&mut self, eye: &Camera, ray: Vec3) {
        let world = self.simulation.world_mut();
        let hit = world
            .query()
            .cast_ray_all(real(eye.position), ray * GRAB_REACH)
            .find(|hit| !world.is_soft_body(&hit.body));
        let Some(hit) = hit else { return };
        if self.walker.has(&hit.body) {
            self.walker.fall(world);
        }
        if world.motion(&hit.body) != Motion::Dynamic {
            return;
        }
        let distance = GRAB_REACH * hit.fraction;
        let end = eye.position + (ray * distance).as_dvec3();
        let at = real(end);
        let nothing = Shape::empty([0.0; 3]).expect("no shape");
        let anchor = world
            .add_body(&nothing, BodySettings::new(at, Motion::Static))
            .expect("the pointer's end");
        let joint = world
            .add_joint(&hit.body, Some(&anchor), Joint::distance(at, at, 0.0, 0.0))
            .expect("a joint");
        world
            .set_joint_limit_spring(&joint, JointAxis::Main, GRAB_SPRING)
            .expect("a spring");
        let (position, rotation) = self.simulation.pose(&hit.body);
        self.held = Some(Held {
            at: rotation.inverse() * (end - position).as_vec3(),
            body: hit.body,
            distance,
            anchor,
        });
    }

    /// Has what was picked up follow the pointer, which now shows what is along `ray`.
    fn pull(&mut self, eye: &Camera, ray: Vec3) {
        let Some(held) = &self.held else { return };
        let end = eye.position + (ray * held.distance).as_dvec3();
        let world = self.simulation.world_mut();
        world
            .set_position(&held.anchor, real(end))
            .expect("the pointer's end");
        world.activate(&held.body);
    }

    fn let_go_of_gone(&mut self) {
        let world = self.simulation.world();
        if self.held.as_ref().is_some_and(|h| !world.contains(&h.body)) {
            self.let_go();
        }
    }

    fn let_go(&mut self) {
        if let Some(held) = self.held.take() {
            self.simulation.remove_body(&held.anchor);
        }
    }

    /// The ends of the spring: on the body as it is shown, and at the pointer.
    fn spring(&self) -> Option<[DVec3; 2]> {
        let held = self.held.as_ref()?;
        let end = |body, at: Vec3| {
            let (position, rotation) = self.simulation.pose(body);
            position + (rotation * at).as_dvec3()
        };
        Some([end(&held.body, held.at), end(&held.anchor, Vec3::ZERO)])
    }

    /// Simulates `seconds` and writes what moved.
    fn advance(&mut self, w: &mut SceneWriter<'_>, seconds: f32) {
        let (simulation, walker) = (&mut self.simulation, &mut self.walker);
        let stepped = simulation.advance(seconds, |step| {
            if walker.is_hit(step.world, step.seconds) {
                walker.fall(step.world);
            }
            walker.step(step);
        });
        // Lost contacts only make this step less exact.
        if let Err(e) = stepped {
            log::warn!("{e}");
        }
        self.broken += simulation.broken_joints().len();
        simulation.write(w).expect("the bodies' transforms");
        walker.write(w, simulation);
    }

    /// Records the kernels that pose the cloth, the walker and its hair.
    fn record(
        &mut self,
        c: &mut SceneCompute<'_, '_>,
        soft_bodies: SoftBodyKernel,
        kernels: &PoseKernels,
    ) {
        self.simulation.record(c, soft_bodies).expect("the cloth");
        let hair = self.simulation.record_hair(c);
        hair.expect("the walker's hair");
        self.walker.record(c, kernels);
    }

    fn readout(&self) -> String {
        let world = self.simulation.world();
        format!(
            "{} bodies, {} awake, {} joints broken\n\
             Space throws a ball, the left mouse button drags things,\n\
             C draws collision shapes, R starts over",
            world.body_count(),
            world.active_bodies().count(),
            self.broken,
        )
    }
}

/// A position as Jolt takes it.
fn real(v: DVec3) -> [Real; 3] {
    v.to_array().map(|x| x as Real)
}

/// The stage, the walker and its clothes, cooked into an in-memory pack.
fn cook() -> Arc<[u8]> {
    let folder = usd_dir();
    // The cloth is made of the cages of the clothes.
    let assets = [
        (STAGE, Subdivision::Hull),
        (walker::STAGE, Subdivision::Hull),
        (clothes::STAGE, Subdivision::Cage),
    ];
    let assets = assets.map(|(name, subdivision)| AssetSpec {
        name: name.into(),
        source: Source::Usd {
            path: folder.join(format!("{name}.usda")),
            settings: UsdSettings {
                subdivision,
                ..UsdSettings::default()
            },
        },
    });
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::Memory, assets.into())],
    };
    orr_cook::cook(&manifest, &Default::default())
        .expect("cook")
        .memory
        .remove(0)
}
