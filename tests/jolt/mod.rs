//! orr_jolt in a scene: the raster of a cooked stage shows its bodies where Jolt has them and
//! nowhere else, with their motion, and so does the raster of a soft body and of a skinned model that
//! an animation and then a ragdoll moves. The GPU moves hair as Jolt does on the CPU.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use orr::pack::material::{Material, slot};
use orr::pack::names::{self, ModelName};
use orr::pack::{Archive, AssetId, Target};
use orr::scene::{
    BoundTexture, InstanceFlags, Lens, MaterialGpu, Opacity, PartitionRef, ProducerId, Projection,
    RasterView, SceneCompute, SceneDesc, SceneId, TextureFilter, ViewDesc, ViewHistoryId,
};
use orr::{Frame, FrameDesc, Renderer};
use orr_animation::{PieceDesc, PoolDesc, PoseKernels, Rig, SkinnedPool};
use orr_cook::{ArchiveSpec, AssetSpec, Manifest, Source, UsdSettings};
use orr_gpu::GpuPtr;
use orr_jolt::jolt::{
    Activation, BodyId, BodySettings, CpuHair, Groom, GroomSettings, HairMaterial, HairVertex,
    JointWeight, Motion, Real, Scalp, ScalpSkin, Shape, SoftBodyVertex, World,
};
use orr_jolt::{
    Assembly, Follower, HairAsset, HairDesc, HairKernels, PhysicsAsset, ShowDesc, ShowHairDesc,
    ShowSoftBodyDesc, Simulation, SimulationDesc, SoftBodyKernel, SoftBodySurface, SpawnDesc,
    SurfaceVertex, Wearer,
};
use orr_math::{Affine3, DVec3, Mat3, Mat4, Quat, UVec2, Vec2, Vec3};
use orr_pack::groom::{GroomInfo, Strands};
use orr_pack::mesh::oct_decode;
use orr_scene::SceneRoot;
use tests::gpu::{assert_clean, device, read_buffer, wait};
use tests::pack::read;
use tests::renderer::{Workers, renderer_desc, time};
use tests::scene::{mount_pack, texels};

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

/// Two boxes that are one mesh, each skinned to a joint that a body stands for.
const PUPPET: &str = r#"#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)

def PhysicsScene "Weightless"
{
    float physics:gravityMagnitude = 0
}

class Cube "Bone" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI", "SkelBindingAPI"]
)
{
    uniform token purpose = "guide"
    double size = 1
    float[] primvars:skel:jointWeights = [1] (
        interpolation = "constant"
    )
}

def SkelRoot "Puppet" (
    prepend apiSchemas = ["SkelBindingAPI"]
)
{
    rel skel:skeleton = </Puppet/Skeleton>

    def Skeleton "Skeleton"
    {
        uniform matrix4d[] bindTransforms = [
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, -1, 0, 1))
        ]
        uniform token[] joints = ["Chest", "Chest/Hand"]
        uniform matrix4d[] restTransforms = [
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, -1, 0, 1))
        ]
    }

    def Mesh "Body" (
        prepend apiSchemas = ["SkelBindingAPI"]
    )
    {
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5, 8, 10, 11, 9, 12, 13, 15, 14, 8, 9, 13, 12, 10, 14, 15, 11, 8, 12, 14, 10, 9, 11, 15, 13]
        point3f[] points = [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, -2.5, -0.5), (0.5, -2.5, -0.5), (-0.5, -1.5, -0.5), (0.5, -1.5, -0.5), (-0.5, -2.5, 0.5), (0.5, -2.5, 0.5), (-0.5, -1.5, 0.5), (0.5, -1.5, 0.5)]
        int[] primvars:skel:jointIndices = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1] (
            interpolation = "vertex"
        )
        float[] primvars:skel:jointWeights = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] (
            interpolation = "vertex"
        )
        uniform token subdivisionScheme = "none"
    }

    def "Chest" (
        prepend references = </Bone>
    )
    {
        int[] primvars:skel:jointIndices = [0] (
            interpolation = "constant"
        )
    }

    def "Hand" (
        prepend references = </Bone>
    )
    {
        matrix4d primvars:skel:geomBindTransform = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, -2, 0, 1))
        int[] primvars:skel:jointIndices = [1] (
            interpolation = "constant"
        )
    }
}
"#;

/// A skull with a jaw, hair and three guides for it. The third strand grows on the jaw, as does the
/// third guide.
fn head() -> String {
    let curves = |name: &str, more: &str, strands: &[(Vec3, u32); 3]| {
        let mut points = String::new();
        let mut joints = Vec::new();
        for (root, joint) in strands {
            for i in 0..STRAND_POINTS {
                let [x, y, z] = (root + strand_way(*root) * i as f32).to_array();
                points += &format!("({x}, {y}, {z}), ");
                joints.push(joint);
            }
        }
        let weights = vec![1; joints.len()];
        format!(
            r#"
    def BasisCurves "{name}" (
        prepend apiSchemas = ["SkelBindingAPI"]
    )
    {{
        uniform token type = "linear"
        int[] curveVertexCounts = [{STRAND_POINTS}, {STRAND_POINTS}, {STRAND_POINTS}]
        point3f[] points = [{points}]
        float[] widths = [{STRAND_WIDTH}] (
            interpolation = "constant"
        )
        int[] primvars:skel:jointIndices = {joints:?} (
            interpolation = "vertex"
        )
        float[] primvars:skel:jointWeights = {weights:?} (
            interpolation = "vertex"
        )
        {more}
    }}
"#
        )
    };
    let hair = curves("Hair", "", &HAIR);
    let guides = curves("Guides", "int primvars:groom_guide = 1", &GUIDES);
    format!(
        r#"#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)

def PhysicsScene "Scene"
{{
}}

def SkelRoot "Head" (
    prepend apiSchemas = ["SkelBindingAPI"]
)
{{
    rel skel:skeleton = </Head/Skeleton>

    def Skeleton "Skeleton"
    {{
        uniform matrix4d[] bindTransforms = [
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, -0.05, -0.1, 1))
        ]
        uniform token[] joints = ["Skull", "Skull/Jaw"]
        uniform matrix4d[] restTransforms = [
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, -0.05, -0.1, 1))
        ]
    }}

    def Mesh "Skull" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "SkelBindingAPI"]
    )
    {{
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5]
        uniform token physics:approximation = "convexHull"
        point3f[] points = [(-0.1, -0.1, -0.1), (0.1, -0.1, -0.1), (-0.1, 0.1, -0.1), (0.1, 0.1, -0.1), (-0.1, -0.1, 0.1), (0.1, -0.1, 0.1), (-0.1, 0.1, 0.1), (0.1, 0.1, 0.1)]
        int[] primvars:skel:jointIndices = [0] (
            interpolation = "constant"
        )
        float[] primvars:skel:jointWeights = [1] (
            interpolation = "constant"
        )
        uniform token purpose = "guide"
        uniform token subdivisionScheme = "none"
    }}
{hair}{guides}}}
"#
    )
}

/// Hair takes two parts for each step of the simulation.
const PART: f32 = 1.0 / 120.0;
const STRAND_POINTS: usize = 9;
const STRAND_WIDTH: f32 = 0.1;
/// Where strands start, and their joints.
const HAIR: [(Vec3, u32); 3] = [
    (Vec3::new(-0.05, 0.1, 0.02), 0),
    (Vec3::new(0.04, 0.1, 0.03), 0),
    (Vec3::new(0.02, -0.08, 0.1), 1),
];
/// Close enough to the strands that none of those are simulated.
const GUIDES: [(Vec3, u32); 3] = [
    (Vec3::new(-0.06, 0.1, 0.01), 0),
    (Vec3::new(0.06, 0.1, 0.02), 0),
    (Vec3::new(0.0, -0.08, 0.1), 1),
];

/// The way from each point of a strand that starts at `root` to the next, at rest.
fn strand_way(root: Vec3) -> Vec3 {
    Vec3::new(root.x, 0.02, root.z).normalize() * 0.03
}

const NAME: &str = "stage";
const EXTENT: u32 = 256;
/// The camera looks down -Z from here.
const EYE: DVec3 = DVec3::new(0.0, 0.0, 10.0);
const PROJECTION: Projection = Projection::Centered {
    fov_y: 0.9,
    near: 0.1,
};
/// The crates' front faces and the wall's.
const CRATE: f32 = 0.5;
const WALL: f32 = -3.0;

#[test]
fn bodies_show_where_jolt_has_them_with_their_motion() {
    let pack = cook(STAGE);
    let mut r = Renderer::new(device(), renderer_desc()).unwrap();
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
                splat_nits: 200.0,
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
        assert!(start.elapsed() < tests::gpu::load_patience(), "no wall");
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
    let mut r = Renderer::new(device(), renderer_desc()).unwrap();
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
    let cloth = world.add_cloth([0.0; 3], &corners, &triangles).unwrap();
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

/// Its chest goes to the right, 0.1 m a step, and its hand up as well. It goes on that way when it
/// becomes a ragdoll, so the model shows no jump and the motion of each frame is that of the bodies.
/// From then on the place of the model goes along.
#[test]
fn a_ragdoll_takes_over_a_skinned_model_with_its_motion() {
    let pack = cook(PUPPET);
    let mut r = Renderer::new(device(), renderer_desc()).unwrap();
    let workers = Workers::with_loading(r.loading(), 1);
    let kernels = PoseKernels::new(&mut r).unwrap();
    let mut frame = 0;
    let mount = mount_pack(&mut r, &pack, &mut frame);
    let archive = Archive::from_memory(pack).unwrap();
    let id = AssetId::from_name(&names::physics(NAME));
    let physics = Arc::new(PhysicsAsset::load(&archive, id).unwrap());
    let name = ModelName::source("Puppet");
    let model = r.model(mount, AssetId::from_name(&name.entry(NAME)));
    let model = model.unwrap();
    let skeleton = r.model_skeleton(model).unwrap().unwrap();
    let rig = Rig::new(r.skeleton_info(mount, skeleton).unwrap());
    let piece = PieceDesc {
        model,
        skeleton: r.skeleton(mount, skeleton).unwrap(),
        remap: None,
        material_set: None,
        flags: InstanceFlags::RASTER | InstanceFlags::RAY,
        rt_range: 100.0,
    };

    let mut world = World::new();
    let gravity = physics.info().worlds[0].gravity;
    world.set_gravity(gravity).unwrap();
    let mut simulation = Simulation::new(world, SimulationDesc::default());
    let mut place = DVec3::new(-2.5, 0.0, 0.0);
    let desc = SpawnDesc {
        position: place,
        ..SpawnDesc::default()
    };
    let mut puppet = simulation.spawn(&physics, &desc).unwrap();
    let world = simulation.world_mut();
    puppet.set_ragdoll(world, skeleton, false).unwrap();

    let mut view = View::new(&mut r, frame + 1);
    let scene = view.scene;
    let scenes = [scene];
    let f = r
        .begin_frame(FrameDesc {
            time: time(frame + 1),
            scenes: &scenes,
            display: None,
        })
        .unwrap();
    let mut w = f.scene(scene).unwrap();
    let desc = PoolDesc {
        scene,
        rig: &rig,
        skeleton: piece.skeleton,
        pieces: &[piece],
        capacity: 1,
        anchor: DVec3::new(5.0, 0.0, 0.0),
    };
    let mut pool = SkinnedPool::new(device(), &mut w, &desc).unwrap();
    let slot = pool.alloc().unwrap();
    pool.teleport(slot, place, Mat3::IDENTITY);
    drop(w);
    wait(f.end().unwrap());

    let info = rig.skeleton();
    let rest = &info.rest;
    let mut pose = vec![Affine3::IDENTITY; rig.joint_count()];
    let mut render = |puppet: &Assembly, simulation: &Simulation, place: DVec3| {
        puppet.skeleton_pose(simulation, skeleton, info, rest, &mut pose);
        pool.pose_cpu(slot, &pose);
        pool.set_transform(slot, place, Mat3::IDENTITY);
        let write = |f: &mut Frame<'_>, pool: &mut SkinnedPool| {
            pool.write(&mut f.scene(scene).unwrap()).unwrap();
        };
        view.render_with(&mut r, &mut pool, write, |c, pool| {
            pool.record(c, &kernels).unwrap();
        })
    };
    let boxes = |puppet: &Assembly, simulation: &Simulation| {
        let bodies = puppet.skeleton_bodies(skeleton);
        let boxes = bodies.map(|(_, body)| simulation.pose(body).0.truncate().as_vec2());
        <[Vec2; 2]>::try_from(boxes.collect::<Vec<_>>()).unwrap()
    };
    let start = boxes(&puppet, &simulation);
    assert_eq!(start, [Vec2::new(-2.5, 0.0), Vec2::new(-2.5, -2.0)]);
    let waited = Instant::now();
    while {
        let render = render(&puppet, &simulation, place);
        start.iter().any(|&at| render.distance(at).is_infinite())
    } {
        assert!(waited.elapsed() < tests::gpu::load_patience(), "no puppet");
    }

    // Half a step more than whole steps, so that each frame is between two of them.
    let step = 1.0 / 60.0;
    let velocities = [Vec2::new(0.1, 0.0), Vec2::new(0.1, 0.05)];
    let mut animated = vec![Affine3::IDENTITY; rig.joint_count()];
    let mut steps = 0.0;
    let mut before = start;
    for frame in 0..14 {
        let falls = frame >= 7;
        if frame == 7 {
            let world = simulation.world_mut();
            puppet.set_ragdoll(world, skeleton, true).unwrap();
        }
        let seconds = if frame == 0 { 1.5 * step } else { step };
        let stepped = simulation.advance(seconds, |step| {
            if !falls {
                steps += 1.0;
                let mut locals = rest.clone();
                locals[0].translation[0] += 0.1 * steps;
                locals[1].translation[1] += 0.05 * steps;
                info.model_pose(&locals, &mut animated);
                puppet.animate(step, skeleton, &animated).unwrap();
            }
        });
        stepped.unwrap();
        let now = boxes(&puppet, &simulation);
        if falls {
            place = now[0].as_dvec2().extend(0.0);
            puppet.move_to(place, Quat::IDENTITY);
        }
        let render = render(&puppet, &simulation, place);
        for ((now, before), velocity) in now.into_iter().zip(before).zip(velocities) {
            if frame > 0 {
                // Less what Jolt damps.
                assert!((now - before).abs_diff_eq(velocity, 2e-3), "frame {frame}");
            }
            render.shows(now, CRATE, before - now);
        }
        before = now;
    }
    let render = render(&puppet, &simulation, place);
    for at in start {
        assert!(render.distance(at).is_infinite(), "left behind at {at}");
    }
    drop(pool);
    drop(simulation);
    drop(workers);
    drop(r);
    assert_clean();
}

/// A head sways and turns, moves its jaw, and jumps somewhere else twice, once in a frame without a
/// step. Its hair is on the way between the last two steps that Jolt's own version for the CPU leads
/// to. So is a copy of it on the skull alone, whose jaw stays as in the bind pose. Only rays hit that,
/// so that it doesn't cover the other one.
#[test]
fn hair_moves_on_a_head_as_on_the_cpu() {
    let pack = cook(&head());
    let mut r = Renderer::new(device(), renderer_desc()).unwrap();
    let workers = Workers::with_loading(r.loading(), 1);
    let kernels = HairKernels::new(&mut r).unwrap();
    let mut frame = 0;
    let mount = mount_pack(&mut r, &pack, &mut frame);
    let archive = Archive::from_memory(pack).unwrap();
    let id = AssetId::from_name(&names::physics(NAME));
    let physics = Arc::new(PhysicsAsset::load(&archive, id).unwrap());
    let name = ModelName::source("Head");
    let model = r.model(mount, AssetId::from_name(&name.entry(NAME)));
    let model = model.unwrap();
    let skeleton = r.model_skeleton(model).unwrap().unwrap();
    let info = r.skeleton_info(mount, skeleton).unwrap();
    let groom = AssetId::from_name(&name.groom(NAME));
    let material = HairMaterial {
        bend_compliance: 1e-2,
        ..HairMaterial::default()
    };
    let settings = GroomSettings {
        materials: vec![material],
        ..GroomSettings::default()
    };
    let desc = HairDesc {
        settings: settings.clone(),
        ..HairDesc::default()
    };
    let hair = HairAsset::load(device(), &archive, groom, &desc);
    let hair = Arc::new(hair.unwrap());

    let blobs = archive.blobs(archive.find(groom).unwrap()).iter();
    let blobs = blobs.map(|blob| read(&archive, blob)).collect::<Vec<_>>();
    let strands = Strands::parse(&GroomInfo::parse(&blobs[0]).unwrap(), &blobs[1]).unwrap();
    let rest = strands.vertices.iter().map(|vertex| vertex.position.into());
    let rest = rest.collect::<Vec<Vec3>>();
    let gravity = physics.info().worlds[0].gravity;

    let mut world = World::new();
    world.set_gravity(gravity).unwrap();
    let mut simulation = Simulation::new(world, SimulationDesc::default());
    let head = simulation.spawn(&physics, &SpawnDesc::default()).unwrap();
    let walks = head.set_ragdoll(simulation.world_mut(), skeleton, false);
    walks.unwrap();
    let (_, skull) = head.skeleton_bodies(skeleton).next().unwrap();
    let character = Wearer::Character {
        assembly: &head,
        skeleton,
        skeleton_info: &info,
    };
    let alone = Wearer::Body(Follower {
        body: skull.clone(),
        local: Affine3::IDENTITY,
    });
    let wearers = [
        (character, InstanceFlags::RASTER | InstanceFlags::RAY),
        (alone, InstanceFlags::RAY),
    ];
    let mut on_cpu = [0, 1].map(|_| OnCpu::new(&rest, &settings, gravity));
    // What each wearer does with the jaw.
    let jaws = |pose: &[Affine3]| {
        let jaw = pose[0].inverse() * pose[1] * info.inverse_binds[1];
        [jaw.into(), Mat4::IDENTITY]
    };

    let mut view = View::new(&mut r, frame + 1);
    let scene = view.scene;
    let producers = [ProducerId(7), ProducerId(8)];
    let mut locals = info.rest.clone();
    locals[1].rotation = Quat::from_rotation_x(0.1).to_array();
    let mut pose = vec![Affine3::IDENTITY; 2];
    info.model_pose(&locals, &mut pose);
    let mut shown = Vec::new();
    let mut steps = 0;
    let mut bent = 0.0f32;
    // In steps. Frames are between steps, and one of them is within the same step as the last.
    let mut time = 0.0;
    let frames = [0.0, 1.5, 1.0, 1.0, 3.0, 0.25];
    let jumps = [
        (5, Vec3::new(0.5, 1.0, -0.5)),
        (10, Vec3::new(-0.5, 0.5, -0.5)),
    ];
    // The step at which the head last started its way, and where.
    let mut from = (0, Vec3::ZERO);
    for (frame, took) in frames.into_iter().chain([1.0; 14]).enumerate() {
        time += took;
        // Whether the last step isn't on the CPU yet.
        let mut unseen = false;
        let stepped = simulation.advance(took / 60.0, |step| {
            if unseen {
                for (on_cpu, jaw) in on_cpu.iter_mut().zip(jaws(&pose)) {
                    on_cpu.step(step.world, skull, jaw, steps, false);
                }
            }
            unseen = true;
            steps += 1;
            let along = (steps - from.0) as f32;
            let way = Vec3::new(0.04 * (0.7 * along).sin(), 0.0, 0.01 * along);
            locals[0].translation = (from.1 + way).to_array();
            locals[0].rotation = Quat::from_rotation_y(0.05 * along).to_array();
            let opens = 0.1 + 0.5 * (0.2 * along).sin();
            locals[1].rotation = Quat::from_rotation_x(opens).to_array();
            info.model_pose(&locals, &mut pose);
            head.animate(step, skeleton, &pose).unwrap();
            for shown in &shown {
                step.pose_hair(shown, &pose);
            }
        });
        stepped.unwrap();
        let jump = jumps.iter().find(|(at, _)| *at == frame);
        if let Some((_, there)) = jump {
            from = (steps, *there);
            let there = there.as_dvec3();
            simulation.teleport(skull, there, Quat::IDENTITY).unwrap();
        }
        let still = frame == 0 || jump.is_some();
        if still || unseen {
            for (on_cpu, jaw) in on_cpu.iter_mut().zip(jaws(&pose)) {
                on_cpu.step(simulation.world(), skull, jaw, steps, still);
            }
        }
        let write = |f: &mut Frame<'_>, simulation: &mut Simulation| {
            let mut w = f.scene(scene).unwrap();
            simulation.write(&mut w).unwrap();
            if !shown.is_empty() {
                return;
            }
            for (producer, (wearer, flags)) in producers.iter().zip(&wearers) {
                let desc = ShowHairDesc {
                    producers: std::slice::from_ref(producer),
                    model,
                    hair: &hair,
                    wearer: wearer.clone(),
                    anchor: DVec3::new(5.0, 0.0, 0.0),
                    flags: *flags,
                    user_tag: 0,
                };
                shown.push(simulation.show_hair(&mut w, &kernels, &desc).unwrap());
                simulation.pose_hair(shown.last().unwrap(), &pose);
            }
        };
        let render = view.render_with(&mut r, &mut simulation, write, |c, simulation| {
            simulation.record_hair(c).unwrap();
        });

        for (on_cpu, producer) in on_cpu.iter_mut().zip(producers) {
            let now = on_cpu.shown(time);
            let before = std::mem::replace(&mut on_cpu.before, now.clone());
            let before = if still { &now } else { &before };
            let on_gpu = render.strands(&r, scene, producer);
            for (time, on_cpu, on_gpu) in
                [("now", &now, &on_gpu[0]), ("before", before, &on_gpu[1])]
            {
                assert_eq!(on_cpu.len(), on_gpu.len());
                for (index, (on_cpu, on_gpu)) in on_cpu.iter().zip(on_gpu).enumerate() {
                    let off = on_cpu.distance(*on_gpu);
                    assert!(
                        off < 1e-4,
                        "frame {frame}, {time}: vertex {index} of {producer:?} is {off} m from \
                         {on_cpu}"
                    );
                }
            }
            let moved = now.iter().zip(&rest).map(|(now, rest)| now.distance(*rest));
            bent = moved.fold(bent, f32::max);
        }
        let (position, rotation) = simulation.pose(skull);
        let tip = on_cpu[0].before[STRAND_POINTS - 1];
        render.shows_strand(position.as_vec3() + rotation * tip);
    }
    assert!(bent > 0.05, "hair that moves by {bent} m shows nothing");

    view.render_with(
        &mut r,
        &mut simulation,
        |f, simulation| {
            let mut w = f.scene(scene).unwrap();
            for shown in shown.drain(..) {
                simulation.hide_hair(&mut w, shown).unwrap();
            }
        },
        |c, simulation| simulation.record_hair(c).unwrap(),
    );
    drop(simulation);
    drop(hair);
    drop(kernels);
    drop(workers);
    drop(r);
    assert_clean();
}

/// The hair of [`head`] as Jolt simulates it on the CPU.
struct OnCpu {
    hair: CpuHair,
    /// Has the skull alone, as a hull.
    around: World,
    hull: BodyId,
    /// From the space of the skull in the bind pose to that now, for what the jaw moves.
    jaw: Mat4,
    /// The steps that led to each state since it started, and its vertices.
    states: Vec<(u32, Vec<Vec3>)>,
    /// The vertices in the last frame.
    before: Vec<Vec3>,
}

impl OnCpu {
    fn new(rest: &[Vec3], settings: &GroomSettings, gravity: Vec3) -> Self {
        let mut around = World::new();
        around.set_gravity(gravity).unwrap();
        let corners = [-0.1, 0.1].map(|x| [-0.1, 0.1].map(|y| [-0.1, 0.1].map(|z| [x, y, z])));
        let hull = Shape::convex_hull(corners.as_flattened().as_flattened()).unwrap();
        let hull = around.add_body(&hull, BodySettings::new([0.0; 3], Motion::Kinematic));
        Self {
            hair: CpuHair::new(groom_of(rest, settings.clone())).unwrap(),
            hull: hull.unwrap(),
            around,
            jaw: Mat4::IDENTITY,
            states: Vec::new(),
            before: Vec::new(),
        }
    }

    /// Follows the `skull` through step `steps`, which `world` just took, in two parts. It starts
    /// over at rest if it is `still`.
    fn step(&mut self, world: &World, skull: &BodyId, jaw: Mat4, steps: u32, still: bool) {
        let last = std::mem::replace(&mut self.jaw, jaw);
        let last = if still { jaw } else { last };
        if still {
            self.hair.reset();
            self.states.clear();
        }
        // Jolt has the skull go back the way that it came.
        let (around, hull) = (&mut self.around, &self.hull);
        let place = |around: &World, (position, rotation)| {
            let placed = around.set_pose(hull, position, rotation, Activation::Activate);
            placed.unwrap();
        };
        place(around, world.pose(skull));
        let velocities = [world.linear_velocity(skull), world.angular_velocity(skull)];
        let [linear, angular] = velocities.map(|velocity| -velocity);
        around.set_velocities(hull, linear, angular).unwrap();
        let ends = [0, 1, 2].map(|part| {
            if part > 0 {
                around.step(PART).unwrap();
            }
            around.pose(hull)
        });
        let [linear, angular] = velocities;
        around.set_velocities(hull, linear, angular).unwrap();
        for (start, end, t) in [(ends[2], ends[1], 0.5), (ends[1], ends[0], 1.0)] {
            place(around, start);
            self.hair.set_transform(end.0, end.1).unwrap();
            let jaw = last + (jaw - last) * t;
            let joints = [Mat4::IDENTITY, jaw].map(|joint| joint.to_cols_array());
            self.hair.set_joints(&joints).unwrap();
            self.hair.step(around, PART).unwrap();
        }
        let moved = self.hair.positions().unwrap().iter().copied();
        self.states.push((steps, moved.map(Vec3::from).collect()));
    }

    /// The vertices to show at `time`, in steps. What is shown is a step behind.
    fn shown(&self, time: f32) -> Vec<Vec3> {
        match &self.states[..] {
            [.., (from, old), (_, new)] => {
                let t = time - 1.0 - *from as f32;
                let ways = old.iter().zip(new);
                ways.map(|(old, new)| old.lerp(*new, t)).collect()
            }
            [(_, new)] => new.clone(),
            [] => unreachable!(),
        }
    }
}

/// [`GUIDES`] for vertices that are at `rest`, each following the closest vertex of all three.
fn groom_of(rest: &[Vec3], settings: GroomSettings) -> Groom {
    let points = GUIDES.map(|(root, _)| {
        let points = (0..STRAND_POINTS).map(|i| root + strand_way(root) * i as f32);
        points.collect::<Vec<_>>()
    });
    let vertices = rest.iter().map(|at| {
        let closest = |guide: usize| {
            let distance = |i: &usize| points[guide][*i].distance(*at);
            let closest = (0..STRAND_POINTS).min_by(|a, b| distance(a).total_cmp(&distance(b)));
            Some((guide * STRAND_POINTS + closest.unwrap()) as u32)
        };
        HairVertex {
            position: at.to_array(),
            guides: [0, 1, 2].map(closest),
        }
    });
    // As in the asset, since Jolt rounds the way that a strand points in relation to them.
    let corners = [
        Vec3::X,
        Vec3::new(-0.5, 0.75f32.sqrt(), 0.0),
        Vec3::new(-0.5, -0.75f32.sqrt(), 0.0),
    ];
    let scalp = GUIDES
        .iter()
        .flat_map(|(root, _)| corners.map(|corner| root + corner * 1e-3));
    let weights = GUIDES
        .iter()
        .flat_map(|&(_, joint)| [JointWeight { joint, weight: 1.0 }; 3]);
    let settings = GroomSettings {
        scalp: Some(Scalp {
            vertices: scalp.map(|corner| corner.to_array()).collect(),
            triangles: vec![[0, 1, 2], [3, 4, 5], [6, 7, 8]],
            skin: Some(ScalpSkin {
                inverse_binds: vec![Mat4::IDENTITY.to_cols_array(); 2],
                weights: weights.collect(),
            }),
        }),
        ..settings
    };
    Groom::with_guides(
        &points.each_ref().map(|points| &**points),
        &vertices.collect::<Vec<_>>(),
        &settings,
    )
    .unwrap()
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
    root: GpuPtr<SceneRoot>,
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
        let kernel = self.kernel;
        self.render_with(r, simulation, write, |c, simulation| {
            simulation.record(c, kernel).unwrap();
        })
    }

    /// Renders a frame after `write`, with the scene compute of `record`.
    fn render_with<S>(
        &mut self,
        r: &mut Renderer,
        moved: &mut S,
        write: impl FnOnce(&mut Frame<'_>, &mut S),
        mut record: impl FnMut(&mut SceneCompute<'_, '_>, &mut S),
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
        write(&mut f, moved);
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
        f.update_scenes(&mut |c| record(c, moved)).unwrap();
        let drawn = f.raster_view(&view).unwrap();
        let RasterView {
            depth,
            motion,
            gbuf_a,
            scene: root,
            ..
        } = drawn;
        wait(f.end().unwrap());
        Render {
            depth: texels(&depth),
            motion: texels(&motion),
            a: texels(&gbuf_a),
            root,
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
        PROJECTION.near() / self.depth[Self::pixel(at)]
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

    /// A strand passes through `at`.
    #[track_caller]
    fn shows_strand(&self, at: Vec3) {
        let z = EYE.z as f32 - PROJECTION.near() / self.depth[Self::pixel_of(at)];
        assert!((z - at.z).abs() < STRAND_WIDTH, "{at} is at {z}");
    }

    /// The vertices of the strands in `producer`'s entry, and where they were the frame before.
    fn strands(&self, r: &Renderer, scene: SceneId, producer: ProducerId) -> [Vec<Vec3>; 2] {
        let entry = r.producer_entry(scene, producer).unwrap().unwrap();
        let root = read_buffer(self.root, 1)[0];
        let batch = read_buffer(root.batches.offset(entry.into()), 1)[0];
        let count = read_buffer(batch.vertex_count, 1)[0];
        [batch.positions, batch.previous].map(|at| {
            let vertices = read_buffer::<[f32; 3]>(at.cast(), count.into());
            vertices.into_iter().map(Vec3::from).collect()
        })
    }

    /// The surface at `now` faces along `normal`, and was at `before` the frame before.
    #[track_caller]
    fn shows_surface(&self, now: Vec3, before: Vec3, normal: Vec3) {
        let pixel = Self::pixel_of(now);
        let (z, a) = (
            EYE.z as f32 - PROJECTION.near() / self.depth[pixel],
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

fn cook(stage: &str) -> Arc<[u8]> {
    static COOKED: AtomicU32 = AtomicU32::new(0);
    let (process, nth) = (std::process::id(), COOKED.fetch_add(1, Ordering::Relaxed));
    let dir = std::env::temp_dir().join(format!("orr-jolt-{process}-{nth}"));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("stage.usda");
    std::fs::write(&path, stage).unwrap();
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
