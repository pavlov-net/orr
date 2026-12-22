//! orr_jolt in a scene: the raster of a cooked stage shows its bodies where Jolt has them and
//! nowhere else, with their motion.

use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::pack::names;
use orr::pack::{Archive, AssetId, Target};
use orr::scene::{
    InstanceFlags, Lens, PartitionRef, Projection, RasterView, RendererDesc, SceneDesc, SceneId,
    TextureFilter, ViewDesc, ViewHistoryId,
};
use orr::{Frame, FrameDesc, Renderer};
use orr_cook::{ArchiveSpec, AssetSpec, Manifest, Source, UsdSettings};
use orr_jolt::jolt::World;
use orr_jolt::{PhysicsAsset, ShowDesc, Simulation, SimulationDesc, SpawnDesc};
use orr_math::{DVec3, Quat, UVec2, Vec2};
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

    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    let mut view = View {
        scene,
        history: r.create_raster_view_history().unwrap(),
        frame,
    };
    let mut shown = None;
    let first = view.render(&mut r, |f| {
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
        .render(&mut r, |_| {})
        .distance(Vec2::ONE)
        .is_infinite()
    {
        assert!(start.elapsed() < Duration::from_secs(30), "no wall");
    }

    // Half a step more than whole steps, so that each frame is between two of them.
    let step = 1.0 / 60.0;
    let mut advance = |simulation: &mut Simulation, seconds: f32| {
        simulation.advance(seconds, |_| {}).unwrap();
        let render = view.render(&mut r, |f| {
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

    let render = view.render(&mut r, |f| {
        let mut w = f.scene(scene).unwrap();
        simulation.hide(&mut w, shown.take().unwrap());
        simulation.despawn(stage);
    });
    render.shows(there, WALL, Vec2::ZERO);
    drop(workers);
    drop(r);
    assert_clean();
}

struct View {
    scene: SceneId,
    history: ViewHistoryId,
    frame: u32,
}

/// What the raster drew: reverse-Z depth, and previous minus current uv.
struct Render {
    depth: Vec<f32>,
    motion: Vec<[half::f16; 2]>,
}

impl View {
    fn render(&mut self, r: &mut Renderer, write: impl FnOnce(&mut Frame<'_>)) -> Render {
        self.frame += 1;
        let scenes = [self.scene];
        let mut f = r
            .begin_frame(FrameDesc {
                time: time(self.frame),
                scenes: &scenes,
                display: None,
            })
            .unwrap();
        write(&mut f);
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
        f.update_scenes(&mut |_| {}).unwrap();
        let RasterView { depth, motion, .. } = f.raster_view(&view).unwrap();
        wait(f.end().unwrap());
        Render {
            depth: texels(&depth),
            motion: texels(&motion),
        }
    }
}

/// What a meter across the view covers at `distance`.
fn pixels_per_meter(distance: f32) -> Vec2 {
    Vec2::new(1.0, -1.0) * PROJECTION.pixels_per_radian(EXTENT) / distance
}

impl Render {
    /// The pixel that shows `at` on the crates' front plane.
    fn pixel(at: Vec2) -> usize {
        let at = at * pixels_per_meter(EYE.z as f32 - CRATE);
        let at = (at + 0.5 * EXTENT as f32).as_uvec2();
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
