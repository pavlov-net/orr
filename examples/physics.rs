//! A USD stage whose bodies, colliders, joints and materials are UsdPhysics prims, cooked with the
//! rest of it and moved by Jolt through `orr_jolt`: balls fall on a wall of crates, a lantern
//! swings on its chain, a motor turns a bar, and a bridge breaks under a weight. The stage is
//! `examples/usd/playground.usda`. A cloth made here hangs from the arm that turns with the bar, in
//! front of a mirror. A character, `examples/usd/walker.usda`, walks in a circle by its clip until a
//! ball knocks it over, and falls as a ragdoll. Each frame steps the world at a fixed rate and
//! writes the bodies that moved, blended between the last two steps, so ray reconstruction and
//! motion blur have their motion. The threads that run orr's loading jobs also build the collision
//! shapes and help with the steps. A world as small as this one would do without the help.
//!
//! `physics [--shapes] [--frames N] [--headless] [--out file.png]`: `--shapes` starts with what
//! Jolt collides and its joints drawn over the view. Headless runs throw a ball at the character,
//! render 480 x 270 for 90 frames unless told otherwise and write the last frame as a PNG.
//!
//! In a windowed run Space throws a ball at the middle of the view, dragging with the left mouse
//! button pulls what it picks up along on a spring, C draws or hides the collision shapes, R starts
//! over, WASD moves, Q and E sink and rise, shift moves faster and dragging with the right mouse
//! button looks around.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use orr::gpu::{
    Device, Format, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint,
};
use orr::lighting::{SceneLightingSettings, ViewLighting};
use orr::math::{DVec3, Mat3, Quat, Vec3};
use orr::output::{Display, DisplayRequest, HookPass, ScreenshotRequest, UiPass, ViewOutput};
use orr::pack::material::{Material, slot};
use orr::pack::names::{self, ModelName};
use orr::pack::{Archive, AssetId, Target};
use orr::scene::{
    BoundTexture, FrameTime, InstanceFlags, Lens, Light, Loading, MaterialGpu, MaterialId, MountId,
    Opacity, PackSource, PartitionRef, ProducerId, Projection, RendererDesc, SceneDesc, SceneId,
    SceneWriter, TextureFilter, Urgency,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_animation::{
    ClipSource, PieceDesc, Playback, PoolDesc, PoseArrays, PoseKernels, Rig, Sample, SkinnedPool,
    SlotId,
};
use orr_atmosphere::{Atmosphere, AtmosphereState};
use orr_cook::{ArchiveSpec, AssetSpec, Manifest, Source, UsdSettings};
use orr_examples::fly::Camera;
use orr_examples::linked::KERNELS;
use orr_examples::mesh::MeshBuilder;
use orr_examples::overlay::Overlay;
use orr_examples::scene::sun;
use orr_examples::window::{KeyCode, Window};
use orr_examples::{
    Capture, Options, Workers, assert_clean, device, enable_reconstruction, fixed_time, mount_at,
};
use orr_jolt::jolt::{
    self, Bend, BodyId, BodySettings, CollisionGroup, ContactCandidate, ContactListener,
    ContactValidation, DebugDrawSettings, GroupFilter, Joint, JointAxis, Motion, Real, Shape,
    SoftBodyConstraints, SoftBodyMesh, SoftBodySettings, SoftBodyVertex, Spawner, Spring, World,
    WorldSettings,
};
use orr_jolt::{
    Assembly, DebugPainter, PhysicsAsset, ShowDesc, ShowSoftBodyDesc, Shown, ShownSoftBody,
    Simulation, SimulationDesc, SoftBodyKernel, SoftBodySurface, SpawnDesc, Step, SurfaceVertex,
};

const STAGE: &str = "playground";
const WALKER: &str = "walker";
/// The skeletal root of the walker's stage, and its clip.
const WALKER_ROOT: &str = "Walker";
const WALK: &str = "Walk";
/// The prototype of the stage's balls, which Space throws more of.
const BALL: &str = "Ball";
/// The stage's body that the cloth hangs from.
const BAR: &str = "/World/Sweeper/Bar";

const HEADLESS_EXTENT: [u32; 2] = [480, 270];
const HEADLESS_FRAMES: u64 = 90;
/// The frame id the first rendered frame follows, so headless runs repeat exactly.
const FIRST_FRAME: u64 = 60;
/// The color of the stage's ground, which the atmosphere's ground carries on to the horizon.
const GROUND_COLOR: [f32; 3] = [0.42, 0.4, 0.36];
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
const CLOTH_COLOR: [f32; 3] = [0.05, 0.16, 0.4];
/// m along each side of the cloth, and its vertices there.
const CLOTH_SIZE: f32 = 1.5;
const CLOTH_VERTICES: u32 = 31;
/// kg/m2
const CLOTH_WEIGHT: f32 = 0.25;
/// Its upper left corner in the space of the bar, just inside the arm.
const CLOTH_CORNER: DVec3 = DVec3::new(0.2, 2.63, 0.0);
/// Solver iterations. With far fewer, balls stretch the cloth until they pass through it.
const CLOTH_ITERATIONS: u32 = 30;
/// 1/s, for the drag of the air. With less, a hard hit whirls the cloth around the arm for seconds.
const CLOTH_DAMPING: f32 = 0.5;
/// The collision group of the cloth and the bar. The stage and the balls count theirs up from 0.
const CLOTH_GROUP: u32 = i32::MAX as u32;
/// The middle of the circle that the walker walks, and its radius in m.
const CIRCLE: DVec3 = DVec3::new(-0.9, 0.0, 3.4);
const CIRCLE_RADIUS: f32 = 1.2;
/// m/s, at which the feet of its clip move back while they are on the ground.
const STROLL_SPEED: f32 = 0.833;
/// m/s from which on what hits the walker knocks it over.
const KNOCK_SPEED: f32 = 3.0;
/// s until its limbs no longer pull toward the pose of the clip.
const LIMP_SECONDS: f32 = 0.7;
/// The most loading workers that help with a step.
const MOST_HELPERS: u16 = 4;

fn main() {
    let options = Options::from_args();
    if let Some(c) = run(&options) {
        let path = options.out_path("physics");
        c.save_png(&path);
        log::info!("wrote {}", path.display());
    }
    assert_clean();
}

/// Runs the example; headless runs and runs with `--out` return their last frame.
pub(crate) fn run(options: &Options) -> Option<Capture> {
    let gpu = device();
    let mut window = (!options.headless).then(|| Window::new("orr physics", 1920, 1080));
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
    if !options.headless {
        enable_reconstruction(&mut renderer);
    }
    let _workers = Workers::machine(renderer.loading());
    let pack = cook();
    let source = PackSource::Memory(Arc::clone(&pack));
    let (mount, mut frame) = mount_at(&mut renderer, source, FIRST_FRAME);
    let archive = Archive::from_memory(pack).expect("archive");
    let loading = renderer.loading();
    let [stage, ball, character] = load_physics(archive, &loading);
    let soft_bodies = SoftBodyKernel::new(&mut renderer).expect("soft body kernel");
    let kernels = PoseKernels::new(&mut renderer).expect("pose kernels");

    let scene = renderer
        .create_scene(&SceneDesc::default(), &SceneLightingSettings::default())
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);
    let atmosphere = Atmosphere {
        ground_albedo: orr_examples::rec2020(GROUND_COLOR),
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
    frame += 1;
    let listed = [scene];
    let f = renderer
        .begin_frame(FrameDesc {
            time: fixed_time(frame),
            scenes: &listed,
            display: None,
        })
        .expect("begin frame");
    let cloth = Material {
        base_color: orr_examples::rec2020(CLOTH_COLOR).to_array(),
        specular_roughness: 0.7,
        double_sided: 1,
        ..Material::default()
    };
    let cloth = MaterialGpu::new(&cloth, &[BoundTexture::NONE; slot::COUNT]);
    let cloth = f.materials().create(&cloth).expect("the cloth's material");
    let cloth = Cloth::new(gpu, cloth);
    let mut w = f.scene(scene).expect("scene writer");
    let walker = Walker::new(gpu, &mut w, scene, rig, character);
    let mut playground = Playground::new(mount, stage, ball, cloth, walker, loading);
    for partition in 0..layout.partitions.len() {
        w.add_partition(&PartitionRef {
            layout: &layout,
            partition,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: f32::INFINITY,
            animation_range: 0.0,
            user_tag: 0,
        })
        .expect("partition");
    }
    playground.start_over(&mut w);
    sky.set_lights(&[w.add_light(&Light::Directional(sun())).expect("sun")]);
    w.set_environment(sky.data());
    w.set_medium(sky.data());
    drop(w);
    f.end().expect("end frame");

    let headless_target = options.headless.then(|| {
        let [w, h] = HEADLESS_EXTENT;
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
    let mut eye = Camera::looking(
        "eye",
        Vec3::new(1.2, 3.0, 9.5),
        Vec3::new(0.6, 1.3, 0.0),
        45.0,
    );
    let capture = options.headless || options.out.is_some();
    let frames = options
        .frames
        .or_else(|| options.headless.then_some(HEADLESS_FRAMES));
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
        // Headless runs step a fixed clock, so they repeat exactly.
        let t = if options.headless {
            fixed_time(i + 1).absolute
        } else {
            started.elapsed().as_secs_f64()
        };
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

        let mut f = renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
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
        if options.headless && i == 0 {
            let way = playground.walker.middle(&playground.simulation) - eye.position;
            playground.throw(&mut w, &eye, way.as_vec3());
        }
        playground.advance(&mut w, time.delta);
        drop(w);

        let id = f.id();
        let (extent, target) = match (&headless_target, f.display()) {
            (Some(t), _) => (HEADLESS_EXTENT, ViewTarget::Texture(t)),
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
            let simulation = &mut playground.simulation;
            simulation.record(c, soft_bodies).expect("the cloth");
            let pool = &mut playground.walker.pool;
            pool.record(c, &kernels).expect("the walker's pose");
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
            overlay.paint(pass, id);
            if let Some(ends) = spring {
                overlay.paint_line(pass, id, ends);
            }
        };
        let mut hooks = ViewHooks {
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
    let captured = last
        .filter(|_| capture)
        .and_then(|(id, _)| renderer.screenshots(history, id).pop())
        .map(|shot| Capture::from_screenshot(&shot));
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

/// The physics entries of the stage, of its ball and of the walker.
fn load_physics(archive: Archive, loading: &Arc<Loading>) -> [Arc<PhysicsAsset>; 3] {
    let archive = Arc::new(archive);
    let jobs = [STAGE, &ModelName::source(BALL).entry(STAGE), WALKER].map(|name| {
        let id = AssetId::from_name(&names::physics(name));
        let archive = Arc::clone(&archive);
        loading.spawn_result(move || PhysicsAsset::load(&archive, id))
    });
    jobs.map(|job| {
        job.wait(loading);
        let loaded = job.take().expect("a finished job").expect("no panic");
        Arc::new(loaded.expect("physics"))
    })
}

/// A square cloth, which hangs down from its first row of vertices.
struct Cloth {
    mesh: SoftBodyMesh,
    surface: Arc<SoftBodySurface>,
    material: MaterialId,
}

impl Cloth {
    fn new(gpu: &Device, material: MaterialId) -> Self {
        let corners = [Vec3::X, Vec3::ZERO, Vec3::NEG_Y, Vec3::new(1.0, -1.0, 0.0)];
        let mut mesh = MeshBuilder::default();
        mesh.quad(0, corners.map(|at| at * CLOTH_SIZE), CLOTH_VERTICES - 1);
        let mesh = mesh.finish();
        let count = mesh.positions.len() as f32;
        let inverse_mass = count / (CLOTH_WEIGHT * CLOTH_SIZE * CLOTH_SIZE);
        let body = mesh.positions.iter();
        let body = body.map(|&at| SoftBodyVertex::new(at, inverse_mass));
        let body = body.collect::<Vec<_>>();
        let uvs = mesh.uvs.expect("uvs");
        let vertices = (0..)
            .zip(uvs)
            .map(|(vertex, uv)| SurfaceVertex { vertex, uv });
        let (triangles, _) = mesh.indices.as_chunks();
        let constraints = SoftBodyConstraints {
            stretch_compliance: 1e-5,
            shear_compliance: 1e-4,
            bend: Bend::Distance(1e-2),
            volumes: &[],
        };
        let surface = SoftBodySurface::new(gpu, &body, &vertices.collect::<Vec<_>>(), triangles);
        Self {
            mesh: SoftBodyMesh::new(&body, triangles, constraints).expect("a cloth"),
            surface: Arc::new(surface.expect("the cloth's surface")),
            material,
        }
    }
}

/// What the renderer has of the walker.
struct WalkerRig {
    rig: Rig,
    playback: Playback,
    skeleton: AssetId,
    piece: PieceDesc<'static>,
}

impl WalkerRig {
    fn load(renderer: &Renderer, mount: MountId) -> Self {
        let name = ModelName::source(WALKER_ROOT);
        let model = AssetId::from_name(&name.entry(WALKER));
        let model = renderer.model(mount, model).expect("the walker");
        let skeleton = renderer.model_skeleton(model).expect("the walker");
        let skeleton = skeleton.expect("the walker's skeleton");
        let info = renderer.skeleton_info(mount, skeleton);
        let mut rig = Rig::new(info.expect("the walker's skeleton"));
        let walk = AssetId::from_name(&name.clip(WALKER, WALK));
        let walk = renderer.decode_clip(mount, walk).expect("the walk");
        let walk = rig.add_clip(ClipSource {
            cpu: Some(walk),
            gpu: None,
        });
        Self {
            rig,
            playback: Playback::looping(walk),
            skeleton,
            piece: PieceDesc {
                model,
                skeleton: renderer.skeleton(mount, skeleton).expect("on the GPU"),
                remap: None,
                material_set: None,
                flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                rt_range: f32::INFINITY,
            },
        }
    }
}

/// A character that walks in a circle until something knocks it over.
struct Walker {
    asset: Arc<PhysicsAsset>,
    skeleton: AssetId,
    rig: Rig,
    playback: Playback,
    poses: PoseArrays,
    pool: SkinnedPool,
    slot: SlotId,
    /// Its bodies, once it is in the world.
    assembly: Option<Assembly>,
    /// Radians around the circle.
    angle: f32,
    /// How hard its limbs still pull toward the pose of the clip, once it falls.
    falling: Option<f32>,
}

impl Walker {
    fn new(
        gpu: &Device,
        w: &mut SceneWriter<'_>,
        scene: SceneId,
        loaded: WalkerRig,
        asset: Arc<PhysicsAsset>,
    ) -> Self {
        let desc = PoolDesc {
            scene,
            rig: &loaded.rig,
            skeleton: loaded.piece.skeleton,
            pieces: &[loaded.piece],
            capacity: 1,
            anchor: DVec3::ZERO,
        };
        let mut pool = SkinnedPool::new(gpu, w, &desc).expect("the walker's pool");
        Self {
            asset,
            skeleton: loaded.skeleton,
            playback: loaded.playback,
            poses: PoseArrays::new(loaded.rig.joint_count(), 1),
            rig: loaded.rig,
            slot: pool.alloc().expect("a slot"),
            pool,
            assembly: None,
            angle: 0.0,
            falling: None,
        }
    }

    /// Where it is on its circle, facing the way it walks.
    fn place(&self) -> (DVec3, Quat) {
        let turn = Quat::from_rotation_y(-self.angle);
        let out = turn * Vec3::X * CIRCLE_RADIUS;
        (CIRCLE + out.as_dvec3(), turn)
    }

    fn assembly(&self) -> &Assembly {
        self.assembly.as_ref().expect("the walker's bodies")
    }

    /// Puts it back on its feet.
    fn start_over(&mut self, simulation: &mut Simulation) {
        if let Some(assembly) = self.assembly.take() {
            simulation.despawn(assembly);
        }
        self.playback.time = 0.0;
        self.angle = 0.0;
        self.falling = None;
        let (position, rotation) = self.place();
        let desc = SpawnDesc {
            position,
            rotation,
            ..SpawnDesc::default()
        };
        let assembly = simulation.spawn(&self.asset, &desc).expect("bodies");
        let world = simulation.world_mut();
        let walks = assembly.set_ragdoll(world, self.skeleton, false);
        walks.expect("the walker's bodies");
        self.sample();
        let pose = self.poses.pose_mut(0);
        let placed = simulation.place(&assembly, self.skeleton, pose.model());
        placed.expect("the walker's bodies");
        self.assembly = Some(assembly);
        let linear = Mat3::from_quat(rotation);
        self.pool.teleport(self.slot, position, linear);
    }

    /// Takes the pose of the clip now.
    fn sample(&mut self) {
        let sample = Sample {
            clip: self.playback.clip,
            time: self.playback.time,
            weight: 1.0,
        };
        self.poses.sample(&self.rig, 0, &[sample]);
        self.poses.pose_mut(0).update_model(&self.rig);
    }

    /// The middle of its chest.
    fn middle(&self, simulation: &Simulation) -> DVec3 {
        let body = self.assembly().body(1).expect("the walker's chest");
        simulation.pose(body).0
    }

    fn has(&self, body: &BodyId) -> bool {
        let mut bodies = self.assembly().skeleton_bodies(self.skeleton);
        bodies.any(|(_, own)| own == body)
    }

    /// Leaves it to the simulation from now on.
    fn fall(&mut self, world: &mut World) {
        if self.falling.is_none() {
            self.falling = Some(1.0);
            let falls = self.assembly().set_ragdoll(world, self.skeleton, true);
            falls.expect("the walker's bodies");
        }
    }

    fn step(&mut self, step: &mut Step<'_>) {
        if self.falling == Some(0.0) {
            return;
        }
        self.playback.advance(&self.rig, step.seconds);
        if self.falling.is_none() {
            self.angle += STROLL_SPEED / CIRCLE_RADIUS * step.seconds;
        }
        let (position, rotation) = self.place();
        self.sample();
        let pose = self.poses.pose_mut(0);
        let assembly = self.assembly.as_mut().expect("the walker's bodies");
        let moved = if let Some(strength) = &mut self.falling {
            *strength = (*strength - step.seconds / LIMP_SECONDS).max(0.0);
            let pulls = assembly.set_drive_strength(step.world, self.skeleton, *strength);
            pulls.and_then(|()| assembly.drive(step, self.skeleton, pose.model()))
        } else {
            assembly.move_to(position, rotation);
            assembly.animate(step, self.skeleton, pose.model())
        };
        moved.expect("the walker's bodies");
    }

    /// Shows it where its bodies are.
    fn write(&mut self, w: &mut SceneWriter<'_>, simulation: &Simulation) {
        let mut pose = self.poses.pose_mut(0);
        let (locals, model) = pose.local_and_model_mut();
        let (skeleton, info) = (self.skeleton, self.rig.skeleton());
        let assembly = self.assembly.as_ref().expect("the walker's bodies");
        assembly.skeleton_pose(simulation, skeleton, info, locals, model);
        self.pool.pose_cpu(self.slot, pose.model());
        let (position, rotation) = self.place();
        let linear = Mat3::from_quat(rotation);
        self.pool.set_transform(self.slot, position, linear);
        self.pool.write(w).expect("the walker's place");
    }
}

/// Finds out what knocks the walker over. That passes through the walker for one step, and then
/// hits a ragdoll that can give way.
struct Knocks {
    /// [`BodyId::bits`] of the walker's bodies, unless it lies on the ground already.
    walker: Vec<u32>,
    /// Those of others that are fast enough.
    fast: Vec<u32>,
    knocked: AtomicBool,
    /// The walker is a ragdoll since then.
    falls: AtomicBool,
}

impl Knocks {
    fn new(simulation: &Simulation, walker: &Walker) -> Self {
        let world = simulation.world();
        let own = walker.assembly().skeleton_bodies(walker.skeleton);
        let own = own.filter(|_| walker.falling.is_none());
        let walker = own.map(|(_, body)| body.bits()).collect::<Vec<_>>();
        let fast = world.active_bodies().filter(|&body| {
            world.linear_velocity(body).length() > KNOCK_SPEED && !walker.contains(&body.bits())
        });
        Self {
            fast: fast.map(BodyId::bits).collect(),
            walker,
            knocked: AtomicBool::new(false),
            falls: AtomicBool::new(false),
        }
    }
}

impl ContactListener for Knocks {
    fn validate(&self, candidate: &ContactCandidate) -> ContactValidation {
        let bodies = [candidate.body1, candidate.body2];
        let any = |of: &[u32]| bodies.iter().any(|body| of.contains(body));
        if !self.falls.load(Ordering::Relaxed) && any(&self.walker) && any(&self.fast) {
            self.knocked.store(true, Ordering::Relaxed);
            return ContactValidation::RejectPair;
        }
        ContactValidation::AcceptPair
    }
}

/// The simulated stage, the walker and the balls thrown at them.
struct Playground {
    simulation: Simulation,
    /// Holds the models.
    mount: MountId,
    stage: Arc<PhysicsAsset>,
    ball: Arc<PhysicsAsset>,
    /// What is in the world: the stage, then the balls.
    placed: Vec<(Assembly, Shown)>,
    cloth: Cloth,
    hanging: Option<(BodyId, ShownSoftBody)>,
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
        ball: Arc<PhysicsAsset>,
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
            ball,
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
        // They pass through each other, or a cloth thrown over the arm would stay up there.
        let together = CollisionGroup {
            filter: GroupFilter::new(1, &[]).expect("a filter"),
            group: CLOTH_GROUP,
            member: 0,
        };
        for body in [&bar, &cloth] {
            let grouped = world.set_collision_group(body, Some(&together));
            grouped.expect("a collision group");
        }
        let row = (0..CLOTH_VERTICES).collect::<Vec<_>>();
        self.simulation.attach(&cloth, &row, &bar);
        let desc = ShowSoftBodyDesc {
            producer: CLOTH,
            surface: &self.cloth.surface,
            material: self.cloth.material,
            opacity: Opacity::Opaque,
            anchor: DVec3::ZERO,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            user_tag: 0,
        };
        let shown = self.simulation.show_soft_body(w, &cloth, &desc);
        self.hanging = Some((cloth, shown.expect("the cloth")));
    }

    /// Puts everything back where the stage has it, without the balls thrown since.
    fn start_over(&mut self, w: &mut SceneWriter<'_>) {
        if let Some((cloth, shown)) = self.hanging.take() {
            let hidden = self.simulation.hide_soft_body(w, shown);
            hidden.expect("the cloth");
            self.simulation.remove_body(&cloth);
        }
        for index in (0..self.placed.len()).rev() {
            self.remove(w, index);
        }
        self.place(w, &Arc::clone(&self.stage), DVec3::ZERO);
        self.hang_cloth(w);
        self.walker.start_over(&mut self.simulation);
        self.let_go_of_gone();
        self.simulation.world_mut().optimize_broad_phase();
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
        self.place(w, &Arc::clone(&self.ball), from);
        let (ball, _) = self.placed.last().expect("just placed");
        let body = ball.body(0).expect("the ball's body");
        let world = self.simulation.world_mut();
        world.set_linear_velocity(body, velocity).expect("a throw");
    }

    /// Picks up what the pointer shows along `ray`, if it can move. Joints don't hold soft bodies.
    fn grab(&mut self, eye: &Camera, ray: Vec3) {
        let world = self.simulation.world_mut();
        let hit = world
            .query()
            .cast_ray(real(eye.position), ray * GRAB_REACH)
            .filter(|hit| !world.is_soft_body(&hit.body));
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
        let knocks = Knocks::new(simulation, walker);
        let knocked = || knocks.knocked.load(Ordering::Relaxed);
        let stepped = simulation.advance_with_contacts(seconds, &knocks, |step| {
            if knocked() {
                walker.fall(step.world);
                knocks.falls.store(true, Ordering::Relaxed);
            }
            walker.step(step);
        });
        // Lost contacts only make this step less exact.
        if let Err(e) = stepped {
            log::warn!("{e}");
        }
        if knocked() {
            walker.fall(simulation.world_mut());
        }
        self.broken += simulation.broken_joints().len();
        simulation.write(w).expect("the bodies' transforms");
        walker.write(w, simulation);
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

/// The stage and the walker, cooked into an in-memory pack.
fn cook() -> Arc<[u8]> {
    let folder = orr_dirs::file(Path::new(env!("CARGO_MANIFEST_DIR")).join("usd"));
    let assets = [STAGE, WALKER].map(|name| AssetSpec {
        name: name.into(),
        source: Source::Usd {
            path: folder.join(format!("{name}.usda")),
            settings: UsdSettings::default(),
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
