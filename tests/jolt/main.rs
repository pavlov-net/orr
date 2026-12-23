//! orr_jolt in a scene: the raster of a cooked stage shows its bodies where Jolt has them and
//! nowhere else, with their motion, and so does the raster of a soft body.

use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::pack::material::{Material, slot};
use orr::pack::names;
use orr::pack::{Archive, AssetId, Target};
use orr::scene::{
    BoundTexture, InstanceFlags, Lens, MaterialGpu, Opacity, PartitionRef, ProducerId, Projection,
    RasterView, RendererDesc, SceneDesc, SceneId, TextureFilter, ViewDesc, ViewHistoryId,
};
use orr::{Frame, FrameDesc, Renderer};
use orr_cook::{ArchiveSpec, AssetSpec, Manifest, Source, UsdSettings};
use orr_jolt::jolt::{
    BodySettings, Motion, Real, Shape, SoftBodyMesh, SoftBodySettings, SoftBodyVertex, World,
};
use orr_jolt::{
    PhysicsAsset, ShowDesc, ShowSoftBodyDesc, Simulation, SimulationDesc, SoftBodyKernel,
    SoftBodySurface, SpawnDesc, SurfaceVertex,
};
use orr_math::{DVec3, Quat, UVec2, Vec2, Vec3};
use orr_pack::mesh::oct_decode;
use orr_scene::testing::{assert_clean, device, wait};
use tests::scene::{Workers, mount_pack, texels, time};

/// A wall that stands still 3 m behind a crate that flies to the right, a step's 0.1 m at a time,
/// and one that rests.
const STAGE: &str = r#"#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)

class Mesh "Box" (
    prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
)
{
    int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
    int[] faceVertexIndices = [0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5]
    point3f[] points = [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (0.5, 0.5, 0.5)]
    uniform token physics:approximation = "boundingCube"
    uniform token subdivisionScheme = "none"
}

def PhysicsScene "Weightless"
{
    float physics:gravityMagnitude = 0
}

def "Wall" (
    prepend references = </Box>
)
{
    double3 xformOp:translate = (0, 0, -3.5)
    float3 xformOp:scale = (20, 20, 1)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
}

def Xform "Flying" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    vector3f physics:velocity = (6, 0, 0)
    double3 xformOp:translate = (-2, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def "Crate" (
        prepend references = </Box>
    )
    {
    }
}

def Xform "Resting" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    double3 xformOp:translate = (-2, -2, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def "Crate" (
        prepend references = </Box>
    )
    {
    }
}
"#;

const NAME: &str = "stage";
const EXTENT: u32 = 256;
/// The camera looks down -Z from here.
const EYE: DVec3 = DVec3::new(0.0, 0.0, 10.0);
const PROJECTION: Projection = Projection {
    fov_y: 0.9,
    near: 0.1,
};
/// The crates' front faces and the wall's.
const CRATE: f32 = 0.5;
const WALL: f32 = -3.0;

#[test]
fn bodies_show_where_jolt_has_them_with_their_motion() {
    let pack = cook();
    let mut r = Renderer::new(device(), RendererDesc::default()).unwrap();
    let workers = Workers::with_loading(r.loading(), 1);
    let mut frame = 0;
    let mount = mount_pack(&mut r, &pack, &mut frame);
    let archive = Archive::from_memory(pack).unwrap();
    let id = AssetId::from_name(&names::physics(NAME));
    let physics = Arc::new(PhysicsAsset::load(&archive, id).unwrap());
    let layout = AssetId::from_name(&names::layout(NAME));
    let mut layout = r.layout(mount, layout).unwrap();
    physics.leave_out_models(&r, &mut layout);

    let mut world = World::new();
    let gravity = physics.info().worlds[0].gravity;
    world.set_gravity(gravity).unwrap();
    let mut simulation = Simulation::new(world, SimulationDesc::default());
    let stage = simulation.spawn(&physics, &SpawnDesc::default()).unwrap();
    let body = |name: &str| {
        let mut bodies = physics.info().bodies.iter();
        let index = bodies.position(|b| b.name == name).unwrap();
        stage.body(index as u32).unwrap().clone()
    };
    let [flying, resting] = ["/Flying", "/Resting"].map(body);

    let mut view = View::new(&mut r, frame);
    let scene = view.scene;
    let mut shown = None;
    let first = view.render(&mut r, &mut simulation, |f, simulation| {
        let mut w = f.scene(scene).unwrap();
        for partition in 0..layout.partitions.len() {
            w.add_partition(&PartitionRef {
                layout: &layout,
                partition,
                flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                rt_range: 100.0,
                animation_range: 0.0,
                user_tag: 0,
            })
            .unwrap();
        }
        let desc = ShowDesc {
            mount,
            anchor: DVec3::new(5.0, 0.0, 0.0),
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: 100.0,
            user_tag: 0,
        };
        shown = Some(simulation.show(&mut w, [&stage], &desc).unwrap());
    });
    let [from, rest] = [Vec2::new(-2.0, 0.0), Vec2::new(-2.0, -2.0)];
    first.shows(from, CRATE, Vec2::ZERO);
    first.shows(rest, CRATE, Vec2::ZERO);

    // The wall's page streams in.
    let start = Instant::now();
    while view
        .render(&mut r, &mut simulation, |_, _| {})
        .distance(Vec2::ONE)
        .is_infinite()
    {
        assert!(start.elapsed() < Duration::from_secs(30), "no wall");
    }

    // Half a step more than whole steps, so that each frame is between two of them.
    let step = 1.0 / 60.0;
    let mut advance = |simulation: &mut Simulation, seconds: f32| {
        simulation.advance(seconds, |_| {}).unwrap();
        let render = view.render(&mut r, simulation, |f, simulation| {
            simulation.write(&mut f.scene(scene).unwrap()).unwrap();
        });
        (render, simulation.pose(&flying).0.truncate().as_vec2())
    };
    let (_, mut before) = advance(&mut simulation, 1.5 * step);
    for _ in 0..12 {
        let (render, now) = advance(&mut simulation, step);
        // Less what Jolt damps.
        assert!((now - before).abs_diff_eq(Vec2::new(0.1, 0.0), 2e-3));
        render.shows(now, CRATE, before - now);
        render.shows(rest, CRATE, Vec2::ZERO);
        before = now;
    }
    assert!(before.x > -1.0, "clear of where it started: {before}");
    let (render, _) = advance(&mut simulation, step);
    render.shows(from, WALL, Vec2::ZERO);

    // It jumps, and flies on from there.
    let there = Vec2::new(1.0, 2.0);
    let position = there.as_dvec2().extend(0.0);
    simulation
        .teleport(&flying, position, Quat::IDENTITY)
        .unwrap();
    let (render, now) = advance(&mut simulation, 0.0);
    assert_eq!(now, there);
    render.shows(there, CRATE, Vec2::ZERO);
    render.shows(before, WALL, Vec2::ZERO);

    assert!(simulation.remove_body(&resting));
    let (render, _) = advance(&mut simulation, 0.0);
    render.shows(rest, WALL, Vec2::ZERO);
    render.shows(there, CRATE, Vec2::ZERO);

    let render = view.render(&mut r, &mut simulation, |f, simulation| {
        let mut w = f.scene(scene).unwrap();
        simulation.hide(&mut w, shown.take().unwrap());
        simulation.despawn(stage);
    });
    render.shows(there, WALL, Vec2::ZERO);
    drop(workers);
    drop(r);
    assert_clean();
}

/// A quad whose left corners are held by a body that stands still and whose right ones by one that
/// flies to the right and away. Every point of it then has a motion of its own, and it turns.
#[test]
fn a_soft_body_shows_where_jolt_has_it_with_its_motion() {
    let mut r = Renderer::new(device(), RendererDesc::default()).unwrap();
    let mut view = View::new(&mut r, 0);
    let scene = view.scene;

    let mut world = World::new();
    world.set_gravity([0.0; 3]).unwrap();
    let [left, right] = [Vec3::new(-2.0, 0.0, CRATE), Vec3::new(1.0, 0.0, CRATE)];
    let velocity = Vec3::new(6.0, 0.0, -3.0);
    let ball = Shape::sphere(0.1).unwrap();
    let bodies = [left, right].map(|at| {
        let at = at.to_array().map(Real::from);
        world.add_body(&ball, BodySettings::new(at, Motion::Kinematic))
    });
    let [still, flying] = bodies.map(Result::unwrap);
    world.set_linear_velocity(&flying, velocity).unwrap();
    let corners = [
        left - Vec3::Y,
        right - Vec3::Y,
        left + Vec3::Y,
        right + Vec3::Y,
    ];
    let corners = corners.map(|at| SoftBodyVertex::new(at, 1.0));
    let triangles = [[0, 1, 2], [1, 3, 2]];
    let mesh = SoftBodyMesh::new(&corners, &triangles, Default::default()).unwrap();
    let cloth = SoftBodySettings::new([0.0; 3]);
    let cloth = world.add_soft_body(&mesh, cloth).unwrap();
    let mut simulation = Simulation::new(world, SimulationDesc::default());
    simulation.attach(&cloth, &[0, 2], &still);
    simulation.attach(&cloth, &[1, 3], &flying);

    let uv = Vec2::ZERO;
    let vertices = [0, 1, 2, 3].map(|vertex| SurfaceVertex { vertex, uv });
    let surface = SoftBodySurface::new(device(), &corners, &vertices, &triangles).unwrap();
    let surface = Arc::new(surface);
    let mut shown = None;
    let first = view.render(&mut r, &mut simulation, |f, simulation| {
        let material = MaterialGpu::new(&Material::default(), &[BoundTexture::NONE; slot::COUNT]);
        let desc = ShowSoftBodyDesc {
            producer: ProducerId(7),
            surface: &surface,
            material: f.materials().create(&material).unwrap(),
            opacity: Opacity::Opaque,
            anchor: DVec3::new(5.0, 0.0, 0.0),
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            user_tag: 0,
        };
        let mut w = f.scene(scene).unwrap();
        shown = Some(simulation.show_soft_body(&mut w, &cloth, &desc).unwrap());
    });
    // Points on it, from the left edge at 0 to the right one at 1.
    let points = [0.1, 0.35, 0.6, 0.9].map(|along| (along, 0.8 * along - 0.4));
    let at = |(along, y): (f32, f32), seconds: f32| {
        left.lerp(right + velocity * seconds, along) + Vec3::Y * y
    };
    for point in points {
        first.shows_surface(at(point, 0.0), at(point, 0.0), Vec3::Z);
    }

    // Half a step more than whole steps, so that each frame is between two of them.
    let step = 1.0 / 60.0;
    let mut advance = |simulation: &mut Simulation, seconds: f32| {
        simulation.advance(seconds, |_| {}).unwrap();
        view.render(&mut r, simulation, |f, simulation| {
            simulation.write(&mut f.scene(scene).unwrap()).unwrap();
        })
    };
    let mut before = 0.0;
    for frame in 0..12 {
        let seconds = if frame == 0 { 1.5 * step } else { step };
        let render = advance(&mut simulation, seconds);
        let now = (frame as f32 + 0.5) * step;
        let across = right + velocity * now - left;
        let normal = Vec3::new(-across.z, 0.0, across.x).normalize();
        for point in points {
            render.shows_surface(at(point, now), at(point, before), normal);
        }
        before = now;
    }

    assert!(simulation.remove_body(&cloth));
    let render = advance(&mut simulation, 0.0);
    assert!(render.distance(Vec2::ZERO).is_infinite(), "it is gone");
    view.render(&mut r, &mut simulation, |f, simulation| {
        let mut w = f.scene(scene).unwrap();
        let shown = shown.take().unwrap();
        simulation.hide_soft_body(&mut w, shown).unwrap();
    });
    drop(surface);
    drop(simulation);
    drop(r);
    assert_clean();
}

struct View {
    scene: SceneId,
    history: ViewHistoryId,
    kernel: SoftBodyKernel,
    frame: u32,
}

/// What the raster drew: reverse-Z depth, previous minus current uv, and the G-buffer's target `a`.
struct Render {
    depth: Vec<f32>,
    motion: Vec<[half::f16; 2]>,
    a: Vec<[u32; 4]>,
}

impl View {
    fn new(r: &mut Renderer, frame: u32) -> Self {
        let scene = r.create_scene(&SceneDesc::default(), &Default::default());
        Self {
            scene: scene.unwrap(),
            history: r.create_raster_view_history().unwrap(),
            kernel: SoftBodyKernel::new(r).unwrap(),
            frame,
        }
    }

    fn render(
        &mut self,
        r: &mut Renderer,
        simulation: &mut Simulation,
        write: impl FnOnce(&mut Frame<'_>, &mut Simulation),
    ) -> Render {
        self.frame += 1;
        let scenes = [self.scene];
        let mut f = r
            .begin_frame(FrameDesc {
                time: time(self.frame),
                scenes: &scenes,
                display: None,
            })
            .unwrap();
        write(&mut f, simulation);
        let view = ViewDesc {
            scene: self.scene,
            history: self.history,
            position: EYE,
            rotation: Quat::IDENTITY,
            projection: PROJECTION,
            lens: Lens::default(),
            render_extent: UVec2::splat(EXTENT),
            output_extent: UVec2::splat(EXTENT),
            jitter: Vec2::ZERO,
            camera_cut: false,
            mip_bias: 0.0,
            texture_filter: TextureFilter::Hardware,
            sample_index: 0,
            seed: 0,
        };
        f.prepare_raster_view(&view).unwrap();
        f.update_scenes(&mut |c| simulation.record(c, self.kernel).unwrap())
            .unwrap();
        let drawn = f.raster_view(&view).unwrap();
        let RasterView {
            depth,
            motion,
            gbuf_a,
            ..
        } = drawn;
        wait(f.end().unwrap());
        Render {
            depth: texels(&depth),
            motion: texels(&motion),
            a: texels(&gbuf_a),
        }
    }
}

/// What a meter across the view covers at `distance`.
fn pixels_per_meter(distance: f32) -> Vec2 {
    Vec2::new(1.0, -1.0) * PROJECTION.pixels_per_radian(EXTENT) / distance
}

/// Where the view shows `at`, in pixels.
fn image(at: Vec3) -> Vec2 {
    at.truncate() * pixels_per_meter(EYE.z as f32 - at.z) + 0.5 * EXTENT as f32
}

impl Render {
    /// The pixel that shows `at` on the crates' front plane.
    fn pixel(at: Vec2) -> usize {
        Self::pixel_of(at.extend(CRATE))
    }

    fn pixel_of(at: Vec3) -> usize {
        let at = image(at).as_uvec2();
        (at.y * EXTENT + at.x) as usize
    }

    /// How far along the view the surface there is.
    fn distance(&self, at: Vec2) -> f32 {
        PROJECTION.near / self.depth[Self::pixel(at)]
    }

    /// The surface in front of the camera at `at`, on the plane at `z`, was at `at + from` the
    /// frame before.
    #[track_caller]
    fn shows(&self, at: Vec2, z: f32, from: Vec2) {
        let (distance, expected) = (self.distance(at), EYE.z as f32 - z);
        assert!(
            (distance / expected - 1.0).abs() < 1e-3,
            "{at} is {distance} m away, not {expected}"
        );
        let motion = Vec2::from(self.motion[Self::pixel(at)].map(f32::from));
        let expected = from * pixels_per_meter(expected) / EXTENT as f32;
        assert!(
            motion.abs_diff_eq(expected, 1e-4),
            "{at} moves by {motion}, not {expected}"
        );
    }

    /// The surface at `now` faces along `normal`, and was at `before` the frame before.
    #[track_caller]
    fn shows_surface(&self, now: Vec3, before: Vec3, normal: Vec3) {
        let pixel = Self::pixel_of(now);
        let (z, a) = (
            EYE.z as f32 - PROJECTION.near / self.depth[pixel],
            self.a[pixel],
        );
        assert!((z - now.z).abs() < 0.02, "{now} is at {z}");
        let motion = Vec2::from(self.motion[pixel].map(f32::from));
        let expected = (image(before) - image(now)) / EXTENT as f32;
        assert!(
            motion.abs_diff_eq(expected, 2e-4),
            "{now} moves by {motion}, not {expected}"
        );
        let faces = Vec3::from(oct_decode(a[1]));
        assert!(
            faces.dot(normal) > 0.9999,
            "{now} faces {faces}, not {normal}"
        );
    }
}

fn cook() -> Arc<[u8]> {
    let dir = std::env::temp_dir().join(format!("orr-jolt-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("stage.usda");
    std::fs::write(&path, STAGE).unwrap();
    let source = Source::Usd {
        path,
        settings: UsdSettings::default(),
    };
    let asset = AssetSpec {
        name: NAME.into(),
        source,
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::Memory, vec![asset])],
    };
    let mut cooked = orr_cook::cook(&manifest, &Default::default()).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(cooked.report.assets[0].warnings, [""; 0]);
    cooked.memory.remove(0)
}
