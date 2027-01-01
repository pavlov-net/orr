//! Every kind of cooked physics record against what the world does with it.

use std::f32::consts::FRAC_PI_2;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};

use orr::math::{Affine3, DAffine3, DVec3, Mat3, Quat, Vec3};
use orr::pack::AssetId;
use orr::pack::collision::CollisionGeometry;
use orr::pack::physics::{
    Axis, Body, BodyKind, Collider, Drive, Filter, Follow, Geometry, Joint, JointKind, Limit,
    Material, PhysicsInfo, Pose, Shape, Surface, World as CookedWorld,
};
use orr::pack::skeleton::{NO_PARENT, SkeletonInfo, Trs};
use orr::pack::sound::SoundMaterial;
use orr_jolt::jolt::{
    self, BodyId, Real, SoftBodyConstraints, SoftBodySettings, SoftBodyVertex, SoftBodyVertexView,
    Spawner, Workers, World, WorldSettings,
};
use orr_jolt::{
    Assembly, PhysicsAsset, Simulation, SimulationDesc, SkinnedVertex, SpawnDesc, Step,
    skinned_mesh,
};

const STEP: f32 = 1.0 / 60.0;
const GRAVITY: f32 = 9.81;

fn at(position: [f64; 3], rotation: Quat) -> Pose {
    Pose {
        position: position.into(),
        rotation,
    }
}

fn body(kind: BodyKind, pose: Pose) -> Body {
    Body {
        name: "body".into(),
        partition: 0,
        world: None,
        kind,
        starts_asleep: false,
        pose,
        mass: 1.0,
        center_of_mass: Vec3::ZERO,
        inertia: Vec3::ONE,
        inertia_rotation: Quat::IDENTITY,
        linear_velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
        models: Vec::new(),
        follow: None,
    }
}

fn shape(body: Option<u32>, pose: Pose, geometry: Geometry) -> Shape {
    Shape {
        name: "shape".into(),
        body,
        partition: 0,
        world: None,
        pose,
        geometry,
        materials: vec![None],
        filter: 0,
        follow: None,
    }
}

fn joint(bodies: [Option<u32>; 2], frames: [Pose; 2], kind: JointKind) -> Joint {
    Joint {
        name: "joint".into(),
        bodies,
        frames,
        partition: 0,
        held_to: Vec::new(),
        collides: true,
        break_force: f32::INFINITY,
        break_torque: f32::INFINITY,
        kind,
    }
}

fn cube(half: f32) -> Geometry {
    Geometry::Box {
        half_extents: Vec3::splat(half),
    }
}

fn info() -> PhysicsInfo {
    PhysicsInfo {
        filters: vec![Filter::default()],
        ..PhysicsInfo::default()
    }
}

fn simulation(gravity: Vec3) -> Simulation {
    simulation_in(World::new(), gravity)
}

fn simulation_in(mut world: World, gravity: Vec3) -> Simulation {
    world.set_gravity(gravity).unwrap();
    let desc = SimulationDesc {
        step_seconds: STEP,
        max_steps: 1000,
        touches: true,
    };
    Simulation::new(world, desc)
}

fn asset(info: PhysicsInfo) -> Arc<PhysicsAsset> {
    let none = |_| unreachable!("no mesh");
    Arc::new(PhysicsAsset::new(info, none).unwrap())
}

fn spawn(sim: &mut Simulation, info: PhysicsInfo) -> Assembly {
    sim.spawn(&asset(info), &SpawnDesc::default()).unwrap()
}

fn run(sim: &mut Simulation, seconds: f32, before: impl FnMut(&mut Step<'_>)) {
    sim.advance(seconds + 0.5 * STEP, before).unwrap();
}

fn real(v: DVec3) -> [Real; 3] {
    v.to_array().map(|x| x as Real)
}

fn double(p: jolt::Position) -> DVec3 {
    DVec3::from_array(<[Real; 3]>::from(p).map(f64::from))
}

#[track_caller]
fn assert_near(a: f32, b: f32, tolerance: f32) {
    assert!((a - b).abs() <= tolerance, "{a} is not near {b}");
}

#[test]
fn shapes_fill_the_space_of_their_records() {
    let sheet = AssetId::from_name("sheet");
    let hulls = AssetId::from_name("hulls");
    let crumb = AssetId::from_name("crumb");
    let grain = AssetId::from_name("grain");
    let geometry = |id| {
        let corners = |low: [f32; 3], high: [f32; 3]| {
            let corner = |i: usize| std::array::from_fn(|k| [low[k], high[k]][i >> k & 1]);
            (0..8).map(corner).collect::<Vec<_>>()
        };
        Ok(match id {
            id if id == sheet || id == crumb => {
                let x = if id == sheet { 1.0 } else { 2e-4 };
                CollisionGeometry::Triangles {
                    points: vec![[-x, 0.0, -x], [-x, 0.0, x], [x, 0.0, x]],
                    triangles: vec![[0, 1, 2]],
                    slots: vec![0],
                }
            }
            id if id == grain => CollisionGeometry::Hulls(vec![corners([1.0; 3], [1.0004; 3])]),
            _ => CollisionGeometry::Hulls(vec![
                corners([-2.0, -1.0, -1.0], [-1.0, 1.0, 1.0]),
                corners([1.0, -1.0, -1.0], [2.0, 0.5, 1.0]),
            ]),
        })
    };
    let mesh = |geometry, double_sided| Geometry::Mesh {
        geometry,
        double_sided,
    };
    let capsule = |half_height, bottom, top| Geometry::Capsule {
        half_height,
        bottom,
        top,
    };
    let cylinder = |half_height, bottom, top| Geometry::Cylinder {
        half_height,
        bottom,
        top,
    };
    let bar = Geometry::Box {
        half_extents: Vec3::new(0.5, 1.0, 1.5),
    };
    let flat = Geometry::Box {
        half_extents: Vec3::new(1.0, 0.0, 1.0),
    };
    let (up, down) = (Vec3::Y, Vec3::NEG_Y);
    /// A ray from 3 m on one side of a point to 1 m on the other, its direction, and how far before
    /// the point it stops.
    type Ray = (Vec3, Vec3, Option<f32>);
    let cases: &[(Geometry, &[Ray])] = &[
        (
            Geometry::Sphere { radius: 0.5 },
            &[
                (Vec3::ZERO, down, Some(0.5)),
                (Vec3::ZERO, Vec3::X, Some(0.5)),
            ],
        ),
        (
            bar,
            &[
                (Vec3::ZERO, Vec3::X, Some(0.5)),
                (Vec3::ZERO, down, Some(1.0)),
                (Vec3::ZERO, Vec3::Z, Some(1.5)),
                (Vec3::new(0.49, 0.0, 1.49), down, Some(1.0)),
            ],
        ),
        (flat, &[(Vec3::new(0.9, 0.0, 0.9), down, Some(0.0))]),
        (
            capsule(1.0, 0.5, 0.5),
            &[
                (Vec3::ZERO, down, Some(1.5)),
                (Vec3::ZERO, Vec3::X, Some(0.5)),
            ],
        ),
        (
            capsule(1.0, 0.5, 0.25),
            &[(Vec3::ZERO, down, Some(1.25)), (Vec3::ZERO, up, Some(1.5))],
        ),
        (
            capsule(1.0, 0.5, 0.0),
            &[(Vec3::ZERO, down, Some(1.0)), (Vec3::ZERO, up, Some(1.5))],
        ),
        // Only one of its balls shows.
        (
            capsule(0.1, 0.5, 0.2),
            &[(Vec3::ZERO, down, Some(0.4)), (Vec3::ZERO, up, Some(0.6))],
        ),
        (
            capsule(0.1, 0.2, 0.5),
            &[(Vec3::ZERO, down, Some(0.6)), (Vec3::ZERO, up, Some(0.4))],
        ),
        (
            cylinder(1.0, 0.5, 0.5),
            &[
                (Vec3::new(0.45, 0.0, 0.0), down, Some(1.0)),
                (Vec3::ZERO, Vec3::X, Some(0.5)),
            ],
        ),
        (
            cylinder(1.0, 0.5, 0.0),
            &[
                (Vec3::new(0.0, -0.5, 0.0), Vec3::X, Some(0.375)),
                (Vec3::ZERO, up, Some(1.0)),
            ],
        ),
        (
            Geometry::Plane,
            &[(Vec3::new(50.0, 0.0, -20.0), down, Some(0.0))],
        ),
        (
            mesh(sheet, false),
            &[
                (Vec3::new(-0.5, 0.0, 0.5), down, Some(0.0)),
                (Vec3::new(-0.5, 0.0, 0.5), up, None),
                (Vec3::new(0.5, 0.0, -0.5), down, None),
            ],
        ),
        (
            mesh(sheet, true),
            &[
                (Vec3::new(-0.5, 0.0, 0.5), down, Some(0.0)),
                (Vec3::new(-0.5, 0.0, 0.5), up, Some(0.0)),
            ],
        ),
        (
            mesh(hulls, false),
            &[
                (Vec3::new(-1.5, 0.0, 0.0), down, Some(1.0)),
                (Vec3::ZERO, down, None),
                (Vec3::new(1.5, 0.0, 0.0), down, Some(0.5)),
            ],
        ),
        // Smaller than what Jolt builds.
        (
            mesh(crumb, false),
            &[
                (Vec3::new(-1e-4, 0.0, 1e-4), down, Some(0.0)),
                (Vec3::new(1e-4, 0.0, -1e-4), down, None),
            ],
        ),
        (
            mesh(grain, false),
            &[
                (Vec3::splat(1.0002), down, Some(0.0)),
                (Vec3::new(1.0006, 1.0, 1.0002), down, None),
            ],
        ),
    ];
    let desc = SpawnDesc {
        position: DVec3::new(20.0, -3.0, 7.0),
        rotation: Quat::from_rotation_x(0.7),
        ..SpawnDesc::default()
    };
    let pose = at([1.0, 2.0, 3.0], Quat::from_rotation_z(0.4));
    // The same as a shape that stands still, and as a part of a body.
    for held in [false, true] {
        for (case, (geometry_of, rays)) in cases.iter().enumerate() {
            let mut cooked = info();
            let on = at([0.0, 4.0, 0.0], Quat::from_rotation_y(1.0));
            let shape = match held {
                false => shape(None, pose, *geometry_of),
                true => {
                    cooked.bodies.push(body(BodyKind::Dynamic, on));
                    shape(Some(0), pose, *geometry_of)
                }
            };
            cooked.shapes.push(shape);
            let asset = Arc::new(PhysicsAsset::new(cooked, geometry).unwrap());
            let mut sim = simulation(Vec3::ZERO);
            let assembly = sim.spawn(&asset, &desc).unwrap();
            let outer = if held { on } else { Pose::IDENTITY };
            let turn = desc.rotation * outer.rotation * pose.rotation;
            let origin = desc.position
                + desc.rotation.as_dquat()
                    * (outer.position + outer.rotation.as_dquat() * pose.position);
            for &(point, direction, expected) in *rays {
                let from = origin + (turn * (point - 3.0 * direction)).as_dvec3();
                let hit = sim
                    .world()
                    .query()
                    .cast_ray(real(from), turn * direction * 4.0);
                let left = hit.as_ref().map(|hit| 3.0 - 4.0 * hit.fraction);
                match (left, expected) {
                    (Some(left), Some(expected)) => assert!(
                        (left - expected).abs() < 2e-3,
                        "case {case}, held {held}: {left} m left of a ray towards {point}, not {expected}"
                    ),
                    (None, None) => {}
                    _ => panic!("case {case}, held {held}: {left:?} for {point}, not {expected:?}"),
                }
                if let Some(hit) = hit {
                    assert_eq!(Some(&hit.body), assembly.shape_body(0));
                }
            }
        }
    }
}

#[test]
fn bodies_have_the_mass_and_motion_of_their_records() {
    let inertia_rotation = Quat::from_rotation_y(0.6);
    let center = Vec3::new(0.1, 0.2, -0.3);
    let moving = Body {
        mass: 2.0,
        center_of_mass: center,
        // As small as a marble's.
        inertia: Vec3::new(1.0, 2.0, 3.0) * 1e-7,
        inertia_rotation,
        linear_velocity: Vec3::X,
        angular_velocity: Vec3::Y,
        ..body(
            BodyKind::Dynamic,
            at([1.0, 0.0, 0.0], Quat::from_rotation_z(0.5)),
        )
    };
    let asleep = Body {
        starts_asleep: true,
        ..body(BodyKind::Dynamic, at([9.0, 0.0, 0.0], Quat::IDENTITY))
    };
    let elsewhere = Body {
        world: Some(1),
        ..body(BodyKind::Dynamic, Pose::IDENTITY)
    };
    let world = |name: &str| CookedWorld {
        name: name.into(),
        gravity: Vec3::ZERO,
    };
    let cooked = PhysicsInfo {
        worlds: vec![world("a"), world("b")],
        bodies: vec![moving.clone(), asleep, elsewhere],
        shapes: (0..3)
            .map(|body| shape(Some(body), Pose::IDENTITY, cube(0.5)))
            .collect(),
        joints: vec![joint(
            [None, Some(1)],
            [at([9.0, 0.0, 0.0], Quat::IDENTITY), Pose::IDENTITY],
            JointKind::Fixed,
        )],
        ..info()
    };
    let mut sim = simulation(Vec3::ZERO);
    let turn = Quat::from_rotation_x(FRAC_PI_2);
    let desc = SpawnDesc {
        position: DVec3::new(0.0, 5.0, 0.0),
        rotation: turn,
        ..SpawnDesc::default()
    };
    let assembly = sim.spawn(&asset(cooked), &desc).unwrap();
    let first = assembly.body(0).unwrap().clone();
    let world = sim.world_mut();
    assert_near(world.mass(&first).unwrap(), 2.0, 1e-6);
    let rotation = turn * moving.pose.rotation;
    let expected = DVec3::new(1.0, 5.0, 0.0) + (rotation * center).as_dvec3();
    let found = double(world.center_of_mass_position(&first));
    assert!(found.distance(expected) < 1e-5, "{found}");
    assert!(world.linear_velocity(&first).distance(turn * Vec3::X) < 1e-5);
    assert!(world.angular_velocity(&first).distance(turn * Vec3::Y) < 1e-5);

    // An impulse along a principal axis changes the spin by its share of that moment.
    world.set_angular_velocity(&first, [0.0; 3]).unwrap();
    let axis = rotation * inertia_rotation * Vec3::X;
    world.add_angular_impulse(&first, axis * 1e-7).unwrap();
    let spin = world.angular_velocity(&first);
    assert!(spin.distance(axis) < 1e-3, "{spin}");

    assert!(!world.is_active(assembly.body(1).unwrap()));
    assert!(assembly.body(2).is_none(), "it is in another world");

    sim.despawn(assembly);
    assert_eq!(sim.world().body_count(), 0);
}

/// The place and turn of the second frame of a joint in the first.
fn between(world: &World, assembly: &Assembly, joint: &Joint) -> (Vec3, Quat) {
    let [(from, turned), (to, turn)] = [0, 1].map(|side| {
        let (position, rotation) = match joint.bodies[side] {
            Some(body) => world.pose(assembly.body(body).unwrap()),
            None => Default::default(),
        };
        let frame = joint.frames[side];
        let position = double(position) + rotation.as_dquat() * frame.position;
        (position, rotation * frame.rotation)
    });
    (
        turned.inverse() * (to - from).as_vec3(),
        turned.inverse() * turn,
    )
}

/// Pushes the second body of a joint of `kind` with a force and a torque along the axes of the first
/// frame, and returns where its frame ends up in the first, and how fast it turns.
fn pushed(kind: JointKind, force: Vec3, torque: Vec3, inertia: f32) -> (Vec3, Quat, f32) {
    // Neither frame is that of its body.
    let frames = [
        at([0.2, 0.1, 0.0], Quat::from_rotation_y(0.8)),
        at([0.0, -0.3, 0.1], Quat::from_rotation_z(-0.5)),
    ];
    let inner = frames[1].rotation.inverse();
    let start = Pose {
        position: frames[0].position - (frames[0].rotation * inner).as_dquat() * frames[1].position,
        rotation: frames[0].rotation * inner,
    };
    let second = Body {
        inertia: Vec3::splat(inertia),
        mass: inertia,
        ..body(BodyKind::Dynamic, start)
    };
    let joint = joint([None, Some(0)], frames, kind);
    let mut sim = simulation(Vec3::ZERO);
    let assembly = spawn(
        &mut sim,
        PhysicsInfo {
            bodies: vec![second],
            joints: vec![joint.clone()],
            ..info()
        },
    );
    let held = assembly.body(0).unwrap().clone();
    let axes = frames[0].rotation;
    run(&mut sim, 6.0, |step| {
        step.world.add_force(&held, axes * force).unwrap();
        step.world.add_torque(&held, axes * torque).unwrap();
    });
    let world = sim.world();
    let (position, rotation) = between(world, &assembly, &joint);
    (position, rotation, world.angular_velocity(&held).length())
}

#[test]
fn joints_stop_where_their_records_do() {
    let turn = |low: f32, high: f32| Limit {
        low: low.to_radians(),
        high: high.to_radians(),
    };
    let limit = |low, high| Limit { low, high };
    let revolute = |limit| JointKind::Revolute { limit, drive: None };
    let prismatic = |limit| JointKind::Prismatic { limit, drive: None };
    // Each joint, the torque, and the turn it ends at.
    let (x, y, z) = (Vec3::X, Vec3::Y, Vec3::Z);
    let spherical = |a: f32, b: f32| JointKind::Spherical {
        cone: [a.to_radians(), b.to_radians()],
    };
    let axis = |limit| Axis { limit, drive: None };
    let locked = [Axis {
        limit: Limit::LOCKED,
        drive: None,
    }; 3];
    let turns = |angular| JointKind::SixAxis {
        linear: locked,
        angular,
        distance: Limit::FREE,
    };
    let only = |k: usize, limit| {
        let mut angular = locked;
        angular[k] = axis(limit);
        turns(angular)
    };
    for (kind, torque, axis, degrees) in [
        (JointKind::Fixed, x, x, 0.0_f32),
        (revolute(turn(-20.0, 50.0)), x, x, 50.0),
        (revolute(turn(-20.0, 50.0)), -x, x, -20.0),
        (revolute(turn(30.0, 60.0)), x, x, 60.0),
        (revolute(turn(30.0, 60.0)), -x, x, 30.0),
        (revolute(turn(-200.0, -170.0)), x, x, -170.0),
        (revolute(turn(-200.0, -170.0)), -x, x, -200.0),
        (revolute(turn(45.0, 45.0)), x, x, 45.0),
        (only(0, turn(-10.0, 25.0)), x, x, 25.0),
        (only(1, turn(-10.0, 25.0)), y, y, 25.0),
        (only(1, turn(-10.0, 25.0)), -y, y, -10.0),
        (only(2, turn(15.0, 15.0)), z, z, 15.0),
        // Jolt's own stop, half a turn from where the frames meet.
        (only(0, turn(100.0, 230.0)), x, x, 180.0),
        (only(0, turn(200.0, 230.0)), x, x, 230.0),
        (only(1, turn(-f32::INFINITY, 25.0)), y, y, 25.0),
        (revolute(turn(-f32::INFINITY, 25.0)), x, x, 25.0),
    ] {
        let (position, rotation, speed) = pushed(kind, Vec3::ZERO, torque, 1.0);
        let expected = Quat::from_axis_angle(axis, degrees.to_radians());
        let off = rotation.angle_between(expected).to_degrees();
        assert!(off < 1.0, "{kind:?} is {off} degrees from {degrees}");
        assert!(speed < 0.05, "{kind:?} still moves at {speed}");
        assert!(position.length() < 0.01, "{kind:?} is off by {position}");
    }

    // Toward y, then toward z.
    for (torque, expected) in [
        (z, Quat::from_rotation_z(20_f32.to_radians())),
        (-y, Quat::from_rotation_y(-40_f32.to_radians())),
    ] {
        let (_, rotation, _) = pushed(spherical(20.0, 40.0), Vec3::ZERO, torque, 1.0);
        let off = (rotation * x).angle_between(expected * x).to_degrees();
        assert!(off < 2.0, "{off} degrees from {expected}");
    }
    // Twist is free, whatever the cone.
    let (_, _, speed) = pushed(spherical(20.0, 40.0), Vec3::ZERO, x, 1.0);
    assert!(speed > 3.0, "{speed}");
    let (_, _, speed) = pushed(revolute(Limit::FREE), Vec3::ZERO, x, 1.0);
    assert!(speed > 3.0, "{speed}");

    let slides = |linear: [Limit; 3], distance| JointKind::SixAxis {
        linear: linear.map(axis),
        angular: locked,
        distance,
    };
    let inf = f32::INFINITY;
    let far = [Limit::FREE; 3];
    for (kind, force, expected) in [
        (prismatic(limit(-0.5, 1.0)), x, x),
        (prismatic(limit(-0.5, 1.0)), -x, -0.5 * x),
        (prismatic(limit(1.0, 2.0)), -x, x),
        (prismatic(limit(-inf, -0.5)), x, -0.5 * x),
        (prismatic(limit(0.25, 0.25)), x, 0.25 * x),
        (
            JointKind::Distance {
                limit: limit(-inf, 2.0),
            },
            y,
            2.0 * y,
        ),
        (
            slides(
                [limit(-1.0, 1.0), limit(0.3, 0.3), limit(0.5, 0.75)],
                Limit::FREE,
            ),
            x + z,
            Vec3::new(1.0, 0.3, 0.75),
        ),
        (slides(far, limit(0.0, 0.6)), -z, -0.6 * z),
    ] {
        let (position, _, speed) = pushed(kind, force, Vec3::ZERO, 1.0);
        let off = position.distance(expected);
        assert!(off < 0.03, "{kind:?} is at {position}, not {expected}");
        assert!(speed < 0.05, "{kind:?} still moves at {speed}");
    }
    let (position, ..) = pushed(prismatic(Limit::FREE), x, Vec3::ZERO, 1.0);
    assert!(position.x > 5.0, "{position}");
}

#[test]
fn drives_pull_as_their_records_say() {
    let drive = Drive {
        acceleration: false,
        target_position: 0.4,
        target_velocity: 0.0,
        stiffness: 20.0,
        damping: 15.0,
        max_force: f32::INFINITY,
    };
    let revolute = |limit, drive| JointKind::Revolute {
        limit,
        drive: Some(drive),
    };
    let six = |k: usize, drive| {
        let free = Axis::FREE;
        let mut axes = [free; 6];
        axes[k].drive = Some(drive);
        let [x, y, z, about @ ..] = axes;
        JointKind::SixAxis {
            linear: [x, y, z],
            angular: about,
            distance: Limit::FREE,
        }
    };
    let turn = |kind, torque, inertia, axis: Vec3| {
        let (_, rotation, _) = pushed(kind, Vec3::ZERO, torque * axis, inertia);
        rotation.to_scaled_axis().dot(axis)
    };
    let (x, z) = (Vec3::X, Vec3::Z);

    // A spring gives way by the torque over its stiffness, and one that accelerates by that over
    // the inertia as well.
    let accelerates = Drive {
        acceleration: true,
        ..drive
    };
    for (torque, inertia) in [(0.0, 1.0), (4.0, 1.0), (4.0, 2.0)] {
        let expected = 0.4 + torque / 20.0;
        let free = revolute(Limit::FREE, drive);
        assert_near(turn(free, torque, inertia, x), expected, 0.01);
        assert_near(turn(six(3, drive), torque, inertia, x), expected, 0.01);
        assert_near(turn(six(5, drive), torque, inertia, z), expected, 0.01);
        // Its frame moves with limits that don't include zero.
        let limit = Limit {
            low: 0.1,
            high: 2.0,
        };
        assert_near(
            turn(revolute(limit, drive), torque, inertia, x),
            expected,
            0.01,
        );
        let expected = 0.4 + torque / inertia / 20.0;
        let free = revolute(Limit::FREE, accelerates);
        assert_near(turn(free, torque, inertia, x), expected, 0.01);
    }
    let (position, ..) = pushed(six(1, drive), Vec3::Y * 4.0, Vec3::ZERO, 1.0);
    assert_near(position.y, 0.6, 0.01);

    let runs = Drive {
        target_velocity: 2.0,
        stiffness: 0.0,
        ..drive
    };
    let (_, _, speed) = pushed(revolute(Limit::FREE, runs), Vec3::ZERO, Vec3::ZERO, 1.0);
    assert_near(speed, 2.0, 0.02);
    let weak = Drive {
        max_force: 1.0,
        ..drive
    };
    let (_, _, speed) = pushed(revolute(Limit::FREE, weak), Vec3::ZERO, 2.0 * x, 1.0);
    assert!(
        speed > 3.0,
        "more torque than it has holds nothing: {speed}"
    );
}

#[test]
fn a_joint_breaks_past_its_limit_and_its_bodies_collide_again() {
    let floor = body(BodyKind::Kinematic, Pose::IDENTITY);
    let held = body(BodyKind::Dynamic, at([0.0, 2.0, 0.0], Quat::IDENTITY));
    let frames = [at([0.0, 2.0, 0.0], Quat::IDENTITY), Pose::IDENTITY];
    let shape = |body| shape(body, Pose::IDENTITY, cube(0.5));
    let joint = |bodies, held_to| Joint {
        held_to,
        collides: false,
        break_force: 15.0,
        ..joint(bodies, frames, JointKind::Fixed)
    };
    breaks(PhysicsInfo {
        bodies: vec![held.clone(), floor],
        shapes: vec![shape(Some(0)), shape(Some(1))],
        joints: vec![joint([Some(1), Some(0)], Vec::new())],
        ..info()
    });
    // The floor is no body.
    breaks(PhysicsInfo {
        bodies: vec![held],
        shapes: vec![shape(Some(0)), shape(None)],
        joints: vec![joint([None, Some(0)], vec![1])],
        ..info()
    });
}

/// Breaks the joint of a copy of `cooked`, and not that of another.
fn breaks(cooked: PhysicsInfo) {
    let mut sim = simulation(Vec3::NEG_Y * GRAVITY);
    let asset = asset(cooked);
    let copies = [0.0, 10.0].map(|x| {
        let position = DVec3::X * x;
        let desc = SpawnDesc {
            position,
            ..SpawnDesc::default()
        };
        sim.spawn(&asset, &desc).unwrap()
    });
    let [body, other] = copies.each_ref().map(|copy| copy.body(0).unwrap().clone());
    let height = |sim: &Simulation, body| double(sim.world().position(body)).y as f32;

    run(&mut sim, 1.0, |_| {});
    assert_near(height(&sim, &body), 2.0, 0.01);
    assert!(sim.broken_joints().is_empty());

    // As much again as its weight.
    run(&mut sim, STEP, |step| {
        step.world.add_force(&body, [0.0, -GRAVITY, 0.0]).unwrap();
    });
    let joints = copies[0].joint(0);
    assert_eq!(sim.broken_joints(), joints);
    // The joint of the other copy still lifts its body, through the one below.
    let below = |x| DVec3::new(x, -1.5, 0.0);
    sim.teleport(&other, below(10.0), Quat::IDENTITY).unwrap();
    run(&mut sim, 4.0, |_| {});
    assert!(sim.broken_joints().is_empty(), "it only broke once");
    assert_near(height(&sim, &body), 1.0, 0.03);
    assert_near(height(&sim, &other), 2.0, 0.01);

    // So does this one once it is repaired.
    sim.world_mut().set_joint_enabled(&joints[0], true);
    sim.teleport(&body, below(0.0), Quat::IDENTITY).unwrap();
    run(&mut sim, 4.0, |_| {});
    assert_near(height(&sim, &body), 2.0, 0.01);
}

fn material(static_friction: f32, dynamic_friction: f32, restitution: f32) -> Material {
    Material {
        name: "material".into(),
        surface: Some(Surface {
            static_friction,
            dynamic_friction,
            restitution,
        }),
        sound: SoundMaterial::Unknown,
    }
}

/// A floor with its top at y = 0, and a cube of 1 m on it.
fn cube_on_floor(materials: Vec<Material>, floor: Option<u32>, on_it: Option<u32>) -> PhysicsInfo {
    let wide = Geometry::Box {
        half_extents: Vec3::new(50.0, 0.5, 50.0),
    };
    let floor = Shape {
        materials: vec![floor],
        ..shape(None, at([0.0, -0.5, 0.0], Quat::IDENTITY), wide)
    };
    let on_it = Shape {
        materials: vec![on_it],
        ..shape(Some(0), Pose::IDENTITY, cube(0.5))
    };
    PhysicsInfo {
        materials,
        bodies: vec![body(BodyKind::Dynamic, at([0.0, 0.5, 0.0], Quat::IDENTITY))],
        shapes: vec![floor, on_it],
        ..info()
    }
}

#[test]
fn surfaces_hold_and_slide_as_their_materials_say() {
    // How far a cube slides in a second along a slope with this gravity, from a start at `speed`.
    let slide = |cooked: PhysicsInfo, slope: f32, speed: f32| {
        let down = Vec3::NEG_Y * GRAVITY;
        let mut sim = simulation(down + Vec3::X * slope * GRAVITY);
        let assembly = spawn(&mut sim, cooked);
        let body = assembly.body(0).unwrap();
        let world = sim.world_mut();
        world.set_linear_velocity(body, [speed, 0.0, 0.0]).unwrap();
        run(&mut sim, 1.0, |_| {});
        double(sim.world().position(body)).x as f32
    };
    // At a constant acceleration, in units of gravity, for a second.
    let slid = |speed: f32, by: f32| speed + 0.5 * by * GRAVITY;
    let sticky = || vec![material(0.6, 0.3, 0.0), material(0.2, 0.2, 0.0)];
    let own = || cube_on_floor(sticky(), Some(0), Some(0));

    assert_near(slide(own(), 0.5, 0.0), 0.0, 0.01);
    // It takes a moment to come loose, and Jolt slows bodies down a little.
    assert_near(slide(own(), 0.7, 0.0), slid(0.0, 0.4), 0.15);
    assert_near(slide(own(), 0.5, 1.0), slid(1.0, 0.2), 0.05);
    // The square root of the product of both, one of which Jolt knows by itself.
    let mixed = 0.3_f32.sqrt() * 0.2_f32.sqrt();
    for (floor, on_it) in [(0, 1), (1, 0)] {
        let cooked = cube_on_floor(sticky(), Some(floor), Some(on_it));
        assert_near(slide(cooked, 0.5, 1.0), slid(1.0, 0.5 - mixed), 0.05);
    }
    // Without a material, as the description of the copy says.
    let plain = cube_on_floor(Vec::new(), None, None);
    assert_near(slide(plain, 0.5, 1.0), slid(1.0, 0.3), 0.05);
}

#[test]
fn each_part_of_a_floor_has_its_own_material() {
    // Ice up to x = 5, then rubber. Under it, a body with a bouncy ball and a dull one.
    let corner = |x: f32, z: f32| [x, 0.0, z];
    let (near, far) = (-20.0, 20.0);
    let points = [near, 5.0, far]
        .into_iter()
        .flat_map(|x| [corner(x, -9.0), corner(x, 9.0)])
        .collect();
    let geometry = |_| {
        Ok(CollisionGeometry::Triangles {
            points: Clone::clone(&points),
            triangles: vec![[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]],
            slots: vec![0, 0, 1, 1],
        })
    };
    let mesh = Geometry::Mesh {
        geometry: AssetId::from_name("floor"),
        double_sided: false,
    };
    let floor = Shape {
        materials: vec![Some(0), Some(1)],
        ..shape(None, Pose::IDENTITY, mesh)
    };
    let cube = Shape {
        materials: vec![Some(1)],
        ..shape(Some(0), Pose::IDENTITY, cube(0.5))
    };
    let start = at([0.0, 0.5, 0.0], Quat::IDENTITY);
    let moving = Body {
        linear_velocity: Vec3::X * 3.0,
        ..body(BodyKind::Dynamic, start)
    };
    let named = |name: &str, friction| Material {
        name: name.into(),
        ..material(friction, friction, 0.0)
    };
    let cooked = PhysicsInfo {
        materials: vec![named("ice", 0.0), named("rubber", 1.0)],
        bodies: vec![moving],
        shapes: vec![floor, cube],
        ..info()
    };
    let asset = Arc::new(PhysicsAsset::new(cooked, geometry).unwrap());
    let mut sim = simulation(Vec3::NEG_Y * GRAVITY);
    let assembly = sim.spawn(&asset, &SpawnDesc::default()).unwrap();
    let body = assembly.body(0).unwrap();
    let speed = |sim: &Simulation| sim.world().linear_velocity(body).x;
    // What the cube lay on in the last step before it slept.
    let under = |sim: &Simulation| {
        let awake = sim.touches().filter(|touches| !touches.is_empty());
        let touches = awake.last().unwrap();
        let sides = touches.iter().flat_map(|touch| touch.sides);
        let floor = sides.filter(|side| side.body != body.bits());
        let names = floor.map(|side| sim.material(&side).unwrap().name.clone());
        names.collect::<Vec<_>>()
    };
    run(&mut sim, 1.4, |_| {});
    assert!(speed(&sim) > 2.7, "{} on ice", speed(&sim));
    assert_eq!(under(&sim), ["ice"]);
    run(&mut sim, 1.6, |_| {});
    assert!(speed(&sim) < 0.05, "{} on rubber", speed(&sim));
    // It stops as soon as most of it is off the ice.
    assert_eq!(under(&sim), ["ice", "rubber"]);
}

#[test]
fn the_bouncier_surface_decides_how_high_a_ball_bounces() {
    let bounce = |floor: f32, ball: f32| {
        let materials = vec![material(0.5, 0.4, floor), material(0.5, 0.4, ball)];
        let mut cooked = cube_on_floor(materials, Some(0), Some(1));
        cooked.shapes[1].geometry = Geometry::Sphere { radius: 0.5 };
        cooked.bodies[0].pose.position.y = 2.5;
        let mut sim = simulation(Vec3::NEG_Y * GRAVITY);
        let assembly = spawn(&mut sim, cooked);
        let body = assembly.body(0).unwrap().clone();
        let mut landed = false;
        let mut top = 0.0_f32;
        run(&mut sim, 1.6, |Step { world, .. }| {
            let speed = world.linear_velocity(&body).y;
            landed |= speed > 0.0;
            if landed {
                top = top.max(world.position(&body).y as f32 - 0.5);
            }
        });
        top
    };
    // Falls 2 m, and gets back up to the square of the restitution of that.
    for (floor, ball) in [(0.7, 0.0), (0.2, 0.7)] {
        assert_near(bounce(floor, ball), 2.0 * 0.49, 0.1);
    }
}

#[test]
fn lent_threads_step_a_pile_to_the_same_place() {
    let after_a_second = |world: World| {
        let mut cooked = cube_on_floor(vec![material(0.6, 0.3, 0.1)], Some(0), Some(0));
        let (cube, on_it) = (cooked.bodies.remove(0), cooked.shapes.remove(1));
        for i in 0..200 {
            let [x, y, z] = [i % 6, i / 36, i / 6 % 6].map(f64::from);
            let start = [1.02 * x + 0.3 * y, 0.6 + 1.1 * y, 1.02 * z];
            cooked.bodies.push(Body {
                pose: at(start, Quat::IDENTITY),
                ..cube.clone()
            });
            cooked.shapes.push(Shape {
                body: Some(i),
                ..on_it.clone()
            });
        }
        let mut sim = simulation_in(world, Vec3::NEG_Y * GRAVITY);
        let assembly = spawn(&mut sim, cooked);
        run(&mut sim, 1.0, |_| {});
        let place = |i| {
            let body = assembly.body(i).unwrap();
            (
                double(sim.world().position(body)),
                sim.world().rotation(body),
            )
        };
        let places = (0..200).map(place).collect::<Vec<_>>();
        (places, sim.touches().flatten().copied().collect::<Vec<_>>())
    };
    let started = Arc::new(AtomicUsize::new(0));
    let spawner = Spawner::new({
        let started = Arc::clone(&started);
        move |task| {
            started.fetch_add(1, Ordering::Relaxed);
            let (begun, wait) = mpsc::channel();
            std::thread::spawn(move || {
                begun.send(()).unwrap();
                task();
            });
            // A step does not wait for a task that has not begun, so it could end before any has.
            wait.recv().unwrap();
        }
    });
    let lent = World::with_settings(WorldSettings {
        workers: Workers::Pool {
            spawner,
            max_tasks: 3,
        },
        ..WorldSettings::default()
    });
    assert_eq!(after_a_second(lent.unwrap()), after_a_second(World::new()));
    assert!(started.load(Ordering::Relaxed) > 0);
}

#[test]
fn groups_and_pairs_pass_through_each_other() {
    // Three cubes over a floor each: one filter for the floors, and a body of two shapes.
    let tall = |x: f64, body, filter| Shape {
        filter,
        ..shape(body, at([x, 0.0, 0.0], Quat::IDENTITY), cube(0.5))
    };
    let falling = |x: f64| body(BodyKind::Dynamic, at([x, 2.0, 0.0], Quat::IDENTITY));
    let group = |groups: &[u32], ignores: &[u32]| Filter {
        groups: groups.to_vec(),
        ignores: ignores.to_vec(),
    };
    let cooked = PhysicsInfo {
        bodies: [0.0, 10.0, 20.0, 30.0].map(falling).to_vec(),
        shapes: vec![
            // Passes through its floor by group, and lands on the next.
            tall(0.0, None, 1),
            tall(0.0, Some(0), 2),
            tall(10.0, None, 0),
            tall(0.0, Some(1), 2),
            // Passes through as a whole.
            tall(20.0, None, 0),
            tall(0.0, Some(2), 0),
            // Only one half of the body does, so it lands on the other.
            tall(30.0, None, 0),
            tall(-0.4, Some(3), 0),
            tall(0.4, Some(3), 0),
        ],
        groups: vec!["floors".into(), "ghosts".into()],
        filters: vec![group(&[], &[]), group(&[0], &[2]), group(&[1], &[1])],
        excluded: vec![
            [Collider::Shape(4), Collider::Body(2)],
            [Collider::Shape(7), Collider::Shape(6)],
        ],
        ..info()
    };
    let mut both_halves = cooked.clone();
    both_halves
        .excluded
        .push([Collider::Shape(6), Collider::Shape(8)]);

    let heights = |cooked: PhysicsInfo| {
        let mut sim = simulation(Vec3::NEG_Y * GRAVITY);
        let assembly = spawn(&mut sim, cooked);
        run(&mut sim, 2.0, |_| {});
        let height = |body| {
            let body = assembly.body(body).unwrap();
            double(sim.world().position(body)).y
        };
        [0, 1, 2, 3].map(height)
    };
    let fell = |heights: [f64; 4]| heights.map(|height| height < -5.0);
    assert_eq!(fell(heights(cooked.clone())), [true, false, true, false]);
    assert_eq!(fell(heights(both_halves)), [true, false, true, true]);

    // Groups apply between copies, but pairs don't.
    let mut sim = simulation(Vec3::NEG_Y * GRAVITY);
    let asset = asset(cooked);
    let floors = sim.spawn(&asset, &SpawnDesc::default()).unwrap();
    let above = SpawnDesc {
        position: DVec3::new(0.0, 3.0, 0.0),
        ..SpawnDesc::default()
    };
    let ghosts = sim.spawn(&asset, &above).unwrap();
    for x in [0, 1, 2, 3] {
        sim.remove_body(&floors.body(x).unwrap().clone());
    }
    for x in [0, 2, 4, 6] {
        sim.remove_body(&ghosts.shape_body(x).unwrap().clone());
    }
    run(&mut sim, 2.0, |_| {});
    let height = |body| {
        let body = ghosts.body(body).unwrap();
        double(sim.world().position(body)).y
    };
    assert_eq!(fell([0, 1, 2, 3].map(height)), [true, false, false, false]);
}

#[test]
fn bodies_follow_the_joints_of_a_skeleton() {
    let id = AssetId::from_name("arm");
    // It is turned and stretched.
    let turn = Quat::from_rotation_y(FRAC_PI_2);
    let linear = Mat3::from_quat(turn) * Mat3::from_diagonal(Vec3::new(2.0, 3.0, 2.0));
    let follow = Follow {
        skeleton: id,
        joint: 1,
        offset: Affine3::from_translation(Vec3::Y),
        linear,
        position: DVec3::new(0.0, 0.0, 100.0),
    };
    let lift = Body {
        follow: Some(follow),
        ..body(BodyKind::Kinematic, Pose::IDENTITY)
    };
    let still = Shape {
        follow: Some(follow),
        ..shape(None, Pose::IDENTITY, cube(0.1))
    };
    let cooked = PhysicsInfo {
        bodies: vec![lift],
        shapes: vec![shape(Some(0), Pose::IDENTITY, cube(0.1)), still],
        ..info()
    };
    let mut sim = simulation(Vec3::ZERO);
    let desc = SpawnDesc {
        position: DVec3::new(0.0, 50.0, 0.0),
        ..SpawnDesc::default()
    };
    let assembly = sim.spawn(&asset(cooked), &desc).unwrap();
    let spin = Quat::from_rotation_z(0.3);
    let joint = Affine3::from_rotation_translation(spin, Vec3::new(1.0, 0.0, 0.0));
    let pose = [Affine3::IDENTITY, joint];
    run(&mut sim, STEP, |step| {
        assembly.animate(step, id, &pose).unwrap();
    });
    let up = linear * (Vec3::X + spin * Vec3::Y);
    let expected = DVec3::new(0.0, 50.0, 100.0) + up.as_dvec3();
    let world = sim.world();
    let bodies = [assembly.body(0).unwrap(), assembly.shape_body(1).unwrap()];
    for (body, moves) in bodies.into_iter().zip([true, false]) {
        let (position, rotation) = world.pose(body);
        let position = double(position);
        assert!(
            position.distance(expected) < 1e-3,
            "{position}, not {expected}"
        );
        // Of a sheared transform, the x axis keeps its direction, and y stays in their plane.
        let [x, z] = [linear * (spin * Vec3::X), turn * Vec3::Z];
        assert!((rotation * Vec3::X).distance(x.normalize()) < 1e-3);
        assert!((rotation * Vec3::Z).distance(z) < 1e-3);
        assert_eq!(world.linear_velocity(body).length() > 100.0, moves);
    }

    // It starts over, and stays there.
    let lift = bodies[0].clone();
    sim.place(&assembly, id, &[Affine3::IDENTITY; 2]).unwrap();
    run(&mut sim, 2.0 * STEP, |_| {});
    let expected = DVec3::new(0.0, 53.0, 100.0);
    assert!(double(sim.world().position(&lift)).distance(expected) < 1e-3);

    assert!(sim.remove_body(&lift));
    run(&mut sim, STEP, |step| {
        assembly.animate(step, id, &pose).unwrap();
    });
}

/// A chain of four joints, each 1 m above the last. The third has no body.
const ARM: [Option<u32>; 4] = [Some(0), Some(1), None, Some(2)];

fn arm() -> (AssetId, SkeletonInfo, PhysicsInfo) {
    let id = AssetId::from_name("arm");
    let up = Trs {
        translation: [0.0, 1.0, 0.0],
        ..Trs::IDENTITY
    };
    let skeleton = SkeletonInfo {
        root: Affine3::from_rotation_x(0.3),
        origin: DVec3::ZERO,
        parents: vec![NO_PARENT, 0, 1, 2],
        rest: vec![Trs::IDENTITY, up, up, up],
        inverse_binds: vec![Affine3::IDENTITY; 4],
        names: ["a", "b", "c", "d"].map(String::from).to_vec(),
    };
    let mut rest = [Affine3::IDENTITY; 4];
    skeleton.model_pose(&skeleton.rest, &mut rest);
    // The skeleton is turned and scaled, and each body turned on its joint.
    let linear = Mat3::from_rotation_y(0.7) * 2.0;
    let position = DVec3::new(3.0, 0.0, 0.0);
    let bodies = (0..).zip(ARM).filter_map(|(joint, has)| {
        has?;
        let from_joint = Quat::from_rotation_z(0.4);
        let offset = Affine3::from_scale_rotation_translation(
            Vec3::splat(0.5),
            from_joint,
            Vec3::new(0.0, 0.5, 0.1),
        );
        let placement = Affine3::from_mat3_translation(linear, position.as_vec3());
        let at = placement * rest[joint as usize] * offset;
        let (_, rotation, translation) = at.to_scale_rotation_translation();
        Some(Body {
            follow: Some(Follow {
                skeleton: id,
                joint,
                offset,
                linear,
                position,
            }),
            ..body(
                BodyKind::Dynamic,
                Pose {
                    position: translation.as_dvec3(),
                    rotation,
                },
            )
        })
    });
    let bodies: Vec<_> = bodies.collect();
    let shapes = (0..bodies.len() as u32).map(|i| shape(Some(i), Pose::IDENTITY, cube(0.1)));
    let info = PhysicsInfo {
        shapes: shapes.collect(),
        bodies,
        ..info()
    };
    (id, skeleton, info)
}

fn locals(skeleton: &SkeletonInfo, bend: f32) -> Vec<Trs> {
    let bent = skeleton.rest.iter().map(|&joint| Trs {
        rotation: Quat::from_rotation_z(bend).to_array(),
        ..joint
    });
    bent.collect()
}

#[track_caller]
fn assert_poses_near(a: &[Affine3], b: &[Affine3], tolerance: f32) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert!(a.abs_diff_eq(*b, tolerance), "{a:?} is not near {b:?}");
    }
}

#[test]
fn a_ragdoll_poses_the_skeleton_it_takes_over_from() {
    let (id, skeleton, cooked) = arm();
    let mut sim = simulation(Vec3::ZERO);
    let desc = SpawnDesc {
        position: DVec3::new(0.0, 50.0, 0.0),
        rotation: Quat::from_rotation_x(0.5),
        ..SpawnDesc::default()
    };
    let mut assembly = sim.spawn(&asset(cooked), &desc).unwrap();
    let posed = |sim: &Simulation, assembly: &Assembly, locals: &[Trs]| {
        let mut out = vec![Affine3::ZERO; 4];
        assembly.skeleton_pose(sim, id, &skeleton, locals, &mut out);
        out
    };
    let model = |locals: &[Trs]| {
        let mut out = vec![Affine3::ZERO; 4];
        skeleton.model_pose(locals, &mut out);
        out
    };
    let on: Vec<_> = assembly.skeleton_bodies(id).map(|(j, _)| j).collect();
    assert_eq!(on, [0, 1, 3]);

    // It is spawned as a ragdoll in the rest pose, whatever the animation does.
    let rest = model(&skeleton.rest);
    let bent = locals(&skeleton, 0.2);
    let mut expected = rest.clone();
    expected[2] = rest[1] * bent[2].to_affine();
    assert_poses_near(&posed(&sim, &assembly, &bent), &expected, 1e-5);

    // The animation moves it, which shows half a step late.
    assembly.set_ragdoll(sim.world_mut(), id, false).unwrap();
    let mut bend = 0.0;
    run(&mut sim, 5.0 * STEP, |step| {
        bend += 0.02;
        let pose = model(&locals(&skeleton, bend));
        assembly.animate(step, id, &pose).unwrap();
    });
    let last = locals(&skeleton, bend);
    let animated = posed(&sim, &assembly, &last);
    let half = model(&locals(&skeleton, bend - 0.01));
    for joint in [0, 1, 3] {
        assert_poses_near(&[animated[joint]], &[half[joint]], 2e-3);
    }

    // It goes on from there on its own.
    let places = |sim: &Simulation| {
        let bodies = assembly.skeleton_bodies(id);
        let places = bodies.map(|(_, body)| double(sim.world().position(body)));
        places.collect::<Vec<_>>()
    };
    let before = places(&sim);
    assembly.set_ragdoll(sim.world_mut(), id, true).unwrap();
    assert_eq!(posed(&sim, &assembly, &last), animated);
    run(&mut sim, 4.5 * STEP, |step| {
        assembly.animate(step, id, &rest).unwrap();
    });
    let moved = before[2].distance(places(&sim)[2]);
    assert!(moved > 0.5, "{moved}");

    // It stays where it is in the world when the model's place changes.
    let ragdoll = posed(&sim, &assembly, &last);
    let shift =
        Affine3::from_mat3_translation(Mat3::from_quat(desc.rotation), desc.position.as_vec3());
    let (position, rotation) = (DVec3::new(1.0, 49.0, 2.0), Quat::from_rotation_y(1.0));
    assembly.move_to(position, rotation);
    let moved = posed(&sim, &assembly, &last);
    let by = Affine3::from_rotation_translation(rotation, position.as_vec3());
    let follow = assembly.asset().info().bodies[0].follow.unwrap();
    let place = Affine3::from_mat3_translation(follow.linear, follow.position.as_vec3());
    let world = |by: Affine3, pose: &[Affine3]| {
        let pose = pose.iter().map(|&joint| by * place * joint);
        pose.collect::<Vec<_>>()
    };
    assert_poses_near(&world(by, &moved), &world(shift, &ragdoll), 1e-4);

    // Once at rest it falls asleep, although each frame says again that it is a ragdoll.
    sim.place(&assembly, id, &rest).unwrap();
    for _ in 0..60 {
        assembly.set_ragdoll(sim.world_mut(), id, true).unwrap();
        run(&mut sim, STEP, |_| {});
    }
    assert_eq!(sim.world().active_bodies().count(), 0);
}

/// A body that stands for `joint`.
fn follow(skeleton: AssetId, joint: u32) -> Follow {
    Follow {
        skeleton,
        joint,
        offset: Affine3::IDENTITY,
        linear: Mat3::IDENTITY,
        position: DVec3::ZERO,
    }
}

fn torso_skeleton() -> SkeletonInfo {
    SkeletonInfo {
        root: Affine3::IDENTITY,
        origin: DVec3::ZERO,
        parents: vec![NO_PARENT],
        rest: vec![Trs::IDENTITY],
        inverse_binds: vec![Affine3::IDENTITY],
        names: vec!["torso".into()],
    }
}

/// A cloth that `wearer` wears. All of its vertices follow `joint` of the skeleton `id`, as far away
/// as `max_distance` gives for each.
fn clothe(
    sim: &mut Simulation,
    (wearer, id, skeleton): (&Assembly, AssetId, &SkeletonInfo),
    points: &[Vec3],
    triangles: &[[u32; 3]],
    joint: u32,
    max_distance: impl Fn(usize) -> f32,
) -> BodyId {
    let vertices = points.iter().map(|&at| SoftBodyVertex::new(at, 100.0));
    let skin = (0..points.len()).map(|vertex| SkinnedVertex {
        joints: [(joint, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)],
        max_distance: max_distance(vertex),
        backstop: None,
    });
    let mesh = skinned_mesh(
        &vertices.collect::<Vec<_>>(),
        triangles,
        SoftBodyConstraints::default(),
        &skeleton.inverse_binds,
        &skin.collect::<Vec<_>>(),
    );
    let settings = SoftBodySettings::new([0.0; 3]);
    let cloth = sim.world().add_soft_body(&mesh.unwrap(), settings);
    let cloth = cloth.unwrap();
    sim.wear(&cloth, wearer, id, skeleton);
    cloth
}

/// Has `cloth` follow `wearer` during `step`.
fn follow_wearer(
    step: &mut Step<'_>,
    cloth: &BodyId,
    (wearer, id, skeleton): (&Assembly, AssetId, &SkeletonInfo),
) {
    let mut pose = vec![Affine3::ZERO; skeleton.joint_count()];
    wearer.next_skeleton_pose(step, id, skeleton, &skeleton.rest, &mut pose);
    step.skin(cloth, DAffine3::IDENTITY, &pose).unwrap();
}

/// Where the world has the vertices of `cloth`, which isn't turned.
fn vertices(sim: &mut Simulation, cloth: &BodyId) -> Vec<DVec3> {
    let center = double(sim.world().position(cloth));
    let read = sim.world_mut().with_soft_body_vertices(cloth, |vertices| {
        let at = |v: &SoftBodyVertexView| center + Vec3::from(v.position).as_dvec3();
        vertices.iter().map(at).collect()
    });
    read.unwrap()
}

#[test]
fn a_cloth_moves_with_the_ragdoll_that_wears_it() {
    let id = AssetId::from_name("torso");
    let skeleton = torso_skeleton();
    let torso = Body {
        follow: Some(follow(id, 0)),
        linear_velocity: Vec3::new(1.0, 2.0, 0.0),
        angular_velocity: Vec3::Y,
        ..body(BodyKind::Dynamic, Pose::IDENTITY)
    };
    let cooked = PhysicsInfo {
        bodies: vec![torso],
        shapes: vec![shape(Some(0), Pose::IDENTITY, cube(0.1))],
        ..info()
    };
    let mut sim = simulation(Vec3::ZERO);
    let wearer = spawn(&mut sim, cooked);

    // The torso holds one edge of a square inside of it. The other edge hangs from that.
    let corners = [(-1.0, 1.0), (1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)];
    let corners = corners.map(|(x, y)| Vec3::new(x, y, 0.0) * 0.05);
    let worn_by = (&wearer, id, &skeleton);
    let triangles = [[0, 2, 1], [1, 2, 3]];
    let cloth = clothe(&mut sim, worn_by, &corners, &triangles, 0, |vertex| {
        if vertex < 2 { 0.0 } else { f32::INFINITY }
    });

    // How far each corner is from where the torso has it.
    let off = |sim: &mut Simulation, steps: u32| {
        run(sim, steps as f32 * STEP, |step| {
            follow_wearer(step, &cloth, worn_by);
        });
        let (torso, turn) = sim.world().pose(wearer.body(0).unwrap());
        let on_torso = corners.map(|at| double(torso) + (turn * at).as_dvec3());
        let vertices = vertices(sim, &cloth);
        [0, 1, 2, 3].map(|i| vertices[i].distance(on_torso[i]))
    };
    let worn = off(&mut sim, 30);
    assert!(worn.iter().all(|&off| off < 0.02), "{worn:?}");

    // The torso hits a wall. The step before expected it to go on.
    let torso = wearer.body(0).unwrap();
    let world = sim.world_mut();
    let speed = Vec3::new(9.0, 0.0, 0.0);
    world.set_velocities(torso, speed, Vec3::ZERO).unwrap();
    let ahead = double(world.position(torso)) + DVec3::X * 0.7;
    let wall = jolt::Shape::cuboid([0.1, 1.0, 1.0]).unwrap();
    let settings = jolt::BodySettings::new(real(ahead), jolt::Motion::Static);
    world.add_body(&wall, settings).unwrap();
    let (mut held, mut longest) = (0.0_f64, 0.0_f64);
    for _ in 0..30 {
        let [a, b, ..] = off(&mut sim, 1);
        held = held.max(a).max(b);
        let at = vertices(&mut sim, &cloth);
        longest = longest
            .max(at[0].distance(at[2]))
            .max(at[1].distance(at[3]));
    }
    assert!(sim.world().linear_velocity(torso).x < 1.0);
    assert!(held < 1e-4, "{held}");
    // It doesn't fly on by itself first.
    assert!(longest < 0.105, "{longest}");

    // Something else pushes the loose edge aside.
    let world = sim.world_mut();
    wearer.set_ragdoll(world, id, false).unwrap();
    world.set_velocities(torso, Vec3::ZERO, Vec3::ZERO).unwrap();
    let (at, turn) = world.pose(torso);
    let below = double(at) + (turn * Vec3::new(0.0, -0.15, 0.03)).as_dvec3();
    let ball = jolt::Shape::sphere(0.11).unwrap();
    let settings = jolt::BodySettings::new(real(below), jolt::Motion::Static);
    world.add_body(&ball, settings).unwrap();
    let [a, b, c, d] = off(&mut sim, 30);
    assert!(a.max(b) < 1e-3 && c.min(d) > 0.01, "{a} {b} {c} {d}");
}

#[test]
fn clothes_go_along_when_their_wearer_is_stopped() {
    let id = AssetId::from_name("figure");
    let arm = Affine3::from_translation(Vec3::new(0.3, 0.0, 0.0));
    let skeleton = SkeletonInfo {
        root: Affine3::IDENTITY,
        origin: DVec3::ZERO,
        parents: vec![NO_PARENT, 0],
        rest: vec![
            Trs::IDENTITY,
            Trs {
                translation: arm.translation.into(),
                ..Trs::IDENTITY
            },
        ],
        inverse_binds: vec![Affine3::IDENTITY, arm.inverse()],
        names: vec!["torso".into(), "arm".into()],
    };
    let part = |joint: u32, at: Affine3| {
        let at = Pose {
            position: at.translation.as_dvec3(),
            rotation: Quat::IDENTITY,
        };
        Body {
            follow: Some(follow(id, joint)),
            ..body(BodyKind::Dynamic, at)
        }
    };
    let cooked = PhysicsInfo {
        bodies: vec![part(0, Affine3::IDENTITY), part(1, arm)],
        shapes: (0..2)
            .map(|body| shape(Some(body), Pose::IDENTITY, cube(0.1)))
            .collect(),
        ..info()
    };
    let mut sim = simulation(Vec3::ZERO);
    let wearer = spawn(&mut sim, cooked);

    // The arm holds the upper edge of a strip whose lower edge lies on the ground, beside a loose
    // piece.
    let rows = [0.0, -0.1, -0.2, -0.3, -0.35];
    let points = rows.map(|y| [-0.05, 0.05].map(|x| arm.transform_point3(Vec3::new(x, y, 0.0))));
    let loose = [[0.5, 0.0], [0.5, 0.1], [0.6, 0.0]].map(|[x, z]| Vec3::new(x, -0.35, z));
    let points = [points.as_flattened(), &loose].concat();
    let triangles = [0, 2, 4, 6].map(|i| [[i, i + 2, i + 1], [i + 1, i + 2, i + 3]]);
    let triangles = [triangles.as_flattened(), &[[10, 11, 12]]].concat();
    let worn_by = (&wearer, id, &skeleton);
    let cloth = clothe(&mut sim, worn_by, &points, &triangles, 1, |vertex| {
        if vertex < 2 { 0.0 } else { f32::INFINITY }
    });
    const GROUND: f64 = -0.36;
    let ground = [[-9.0, -9.0], [-9.0, 9.0], [9.0, 9.0], [9.0, -9.0]];
    let ground = ground.map(|[x, z]| Vec3::new(x, GROUND as f32, z));
    let ground = jolt::Shape::mesh(&ground, &[[0, 1, 2], [0, 2, 3]]).unwrap();
    let ceiling = jolt::Shape::cuboid([9.0, 0.1, 9.0]).unwrap();
    for (shape, y) in [(&ground, 0.0), (&ceiling, 0.25)] {
        let at = real(DVec3::Y * y);
        let settings = jolt::BodySettings::new(at, jolt::Motion::Static);
        sim.world().add_body(shape, settings).unwrap();
    }
    let rest = [Affine3::IDENTITY, arm];
    sim.place_skinned(&cloth, DAffine3::IDENTITY, &rest)
        .unwrap();

    // The arm goes with the torso once it has no body.
    for gone in [false, true] {
        for body in [0, 1] {
            let body = wearer.body(body).unwrap();
            let world = sim.world_mut();
            if world.contains(body) {
                let up = Vec3::new(0.0, 9.0, 0.0);
                world.set_velocities(body, up, Vec3::ZERO).unwrap();
            }
        }
        let mut hit = false;
        for nth in 0..10 {
            run(&mut sim, STEP, |step| {
                if gone && nth == 0 {
                    assert!(step.remove_body(wearer.body(1).unwrap()));
                }
                follow_wearer(step, &cloth, worn_by);
            });
            let world = sim.world();
            let torso = wearer.body(0).unwrap();
            hit |= world.linear_velocity(torso).y < 1.0;
            let (on, turn) = world.pose(torso);
            let on = match gone {
                false => double(world.position(wearer.body(1).unwrap())),
                true => double(on) + (turn * arm.translation).as_dvec3(),
            };
            let at = vertices(&mut sim, &cloth);
            let [a, b, c, d, loose] = [0, 1, 8, 9, 10].map(|i| at[i]);
            let off = a.midpoint(b).distance(on);
            assert!(off < 1e-3, "gone {gone}: {off} from the arm");
            assert!(c.min(d).y > GROUND - 0.02, "gone {gone}: {c} {d}");
            assert!((loose.y + 0.35).abs() < 1e-3, "gone {gone}: {loose}");
        }
        assert!(hit, "the ceiling stops it");
    }

    // The arm stays when a game hides the torso.
    let hidden = [Affine3::from_scale(Vec3::ZERO), arm];
    run(&mut sim, STEP, |step| {
        step.skin(&cloth, DAffine3::IDENTITY, &hidden).unwrap();
    });
    let at = vertices(&mut sim, &cloth);
    let off = at[0].midpoint(at[1]).distance(arm.translation.as_dvec3());
    assert!(off < 1e-3, "{off} from the arm");
}

#[test]
fn motors_pull_a_ragdoll_toward_an_animated_pose() {
    let drive = Drive {
        acceleration: true,
        target_position: 0.0,
        target_velocity: 0.0,
        stiffness: 400.0,
        damping: 40.0,
        max_force: f32::INFINITY,
    };
    let free = Axis {
        limit: Limit::FREE,
        drive: Some(drive),
    };
    let locked = Axis {
        limit: Limit::LOCKED,
        drive: None,
    };
    let revolute = JointKind::Revolute {
        limit: Limit::FREE,
        drive: Some(drive),
    };
    let six = JointKind::SixAxis {
        linear: [locked; 3],
        angular: [free; 3],
        distance: Limit::FREE,
    };
    let prismatic = JointKind::Prismatic {
        limit: Limit::FREE,
        drive: Some(drive),
    };
    let past_half_a_turn = JointKind::Revolute {
        limit: Limit {
            low: 0.35,
            high: 3.5,
        },
        drive: Some(drive),
    };
    for (kind, bend) in [
        (revolute, 0.7),
        (past_half_a_turn, 3.3),
        (six, 0.7),
        (prismatic, 0.0),
    ] {
        let (id, skeleton, mut cooked) = arm();
        let slides = matches!(kind, JointKind::Prismatic { .. });
        // Between the first two bodies, where their joints meet, with x along the axis that the
        // pose moves it.
        let [a, b] = [0, 1].map(|i| cooked.bodies[i].pose);
        let mut rest = [Affine3::IDENTITY; 4];
        skeleton.model_pose(&skeleton.rest, &mut rest);
        let follow = cooked.bodies[0].follow.unwrap();
        let place = Affine3::from_mat3_translation(follow.linear, follow.position.as_vec3());
        let joint_at = place * rest[1];
        let axis = joint_at.matrix3 * if slides { Vec3::Y } else { Vec3::Z };
        let along = Quat::from_rotation_arc(Vec3::X, axis.normalize());
        let frame = |pose: Pose| {
            let back = pose.rotation.inverse();
            let from = joint_at.translation.as_dvec3() - pose.position;
            at((back.as_dquat() * from).to_array(), back * along)
        };
        cooked.joints = vec![joint([Some(0), Some(1)], [frame(a), frame(b)], kind)];
        cooked.bodies.truncate(2);
        cooked.shapes.truncate(2);
        cooked.joints[0].collides = false;

        let mut sim = simulation(Vec3::ZERO);
        let assembly = spawn(&mut sim, cooked);
        let mut target = skeleton.rest.clone();
        match slides {
            true => target[1].translation = [0.0, 1.5, 0.0],
            false => target[1].rotation = Quat::from_rotation_z(bend).to_array(),
        }
        let mut goal = vec![Affine3::ZERO; 4];
        skeleton.model_pose(&target, &mut goal);
        let reached = |sim: &Simulation| {
            let mut out = vec![Affine3::ZERO; 4];
            assembly.skeleton_pose(sim, id, &skeleton, &skeleton.rest, &mut out);
            let local = out[0].inverse() * out[1];
            local.abs_diff_eq(target[1].to_affine(), 0.01)
        };
        // Without strength nothing pulls.
        assembly
            .set_drive_strength(sim.world_mut(), id, 0.0)
            .unwrap();
        run(&mut sim, 2.0, |step| {
            assembly.drive(step, id, &goal).unwrap();
        });
        assert!(!reached(&sim), "{kind:?}");
        assembly
            .set_drive_strength(sim.world_mut(), id, 1.0)
            .unwrap();
        run(&mut sim, 2.0, |step| {
            assembly.drive(step, id, &goal).unwrap();
        });
        assert!(reached(&sim), "{kind:?}");

        // A joint goes with its bodies.
        assert!(sim.remove_body(assembly.body(1).unwrap()));
        run(&mut sim, STEP, |step| {
            assembly.set_drive_strength(step.world, id, 0.5).unwrap();
            assembly.drive(step, id, &goal).unwrap();
        });
    }
}

#[test]
fn wind_moves_clothes_that_were_at_rest() {
    let id = AssetId::from_name("torso");
    let skeleton = torso_skeleton();
    let cooked = PhysicsInfo {
        bodies: vec![Body {
            follow: Some(follow(id, 0)),
            ..body(BodyKind::Dynamic, Pose::IDENTITY)
        }],
        shapes: vec![shape(Some(0), Pose::IDENTITY, cube(0.1))],
        ..info()
    };
    let mut sim = simulation(Vec3::ZERO);
    let wearer = spawn(&mut sim, cooked);
    let worn_by = (&wearer, id, &skeleton);
    let points = [Vec3::ZERO, Vec3::X * 0.1, Vec3::Y * -0.1];
    let cloth = clothe(&mut sim, worn_by, &points, &[[0, 2, 1]], 0, |vertex| {
        if vertex < 2 { 0.0 } else { f32::INFINITY }
    });
    let wind = Vec3::Z * 0.01;
    // How far the loose corner gets in `steps`.
    let blow = |sim: &mut Simulation, steps: u32, wind: Vec3| {
        let from = vertices(sim, &cloth)[2];
        run(sim, steps as f32 * STEP, |step| {
            if wind != Vec3::ZERO {
                step.world.add_force(&cloth, wind).unwrap();
            }
            follow_wearer(step, &cloth, worn_by);
        });
        vertices(sim, &cloth)[2].distance(from)
    };
    assert!(blow(&mut sim, 1, wind) > 0.0);
    blow(&mut sim, 240, Vec3::ZERO);
    assert_eq!(blow(&mut sim, 1, Vec3::ZERO), 0.0, "it keeps moving");
    assert!(blow(&mut sim, 1, wind) > 0.0);

    // It can be removed while the wind still wants to move it, and while something holds it.
    let torso = wearer.body(0).unwrap();
    sim.attach(&cloth, &[2], torso);
    sim.world_mut().add_force(&cloth, wind).unwrap();
    assert!(sim.remove_body(&cloth));
    run(&mut sim, STEP, |_| {});
}

#[test]
fn clothes_come_to_rest_on_the_ground_that_their_wearer_lies_on() {
    let id = AssetId::from_name("torso");
    let skeleton = torso_skeleton();
    let cooked = PhysicsInfo {
        bodies: vec![Body {
            follow: Some(follow(id, 0)),
            ..body(BodyKind::Dynamic, Pose::IDENTITY)
        }],
        shapes: vec![shape(Some(0), Pose::IDENTITY, cube(0.1))],
        ..info()
    };
    let mut sim = simulation(Vec3::new(0.0, -9.81, 0.0));
    let wearer = spawn(&mut sim, cooked);
    const GROUND: f64 = -0.2;
    let ground = jolt::Shape::cuboid([9.0, 1.0, 9.0]).unwrap();
    let at = real(DVec3::Y * (GROUND - 1.0));
    let ground_settings = jolt::BodySettings::new(at, jolt::Motion::Static);
    let ground = sim.world().add_body(&ground, ground_settings).unwrap();

    // A square under the torso, which would have it deeper than the ground lets it be.
    let points = [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)];
    let points = points.map(|(x, z)| Vec3::new(0.15 * x, -0.15, 0.15 * z));
    let worn_by = (&wearer, id, &skeleton);
    let triangles = [[0, 1, 2], [2, 1, 3]];
    let cloth = clothe(&mut sim, worn_by, &points, &triangles, 0, |_| 0.01);
    let ball = jolt::Shape::sphere(0.02).unwrap();
    let below = real(DVec3::new(0.15, GROUND - 0.1, 0.15));
    let ball_settings = jolt::BodySettings::new(below, jolt::Motion::Kinematic);
    let ball = sim.world().add_body(&ball, ball_settings).unwrap();
    let mut start = jolt::WorldState::new();
    sim.world_mut().save_state(&mut start);
    // Where a step leads the corners.
    let step = |sim: &mut Simulation| {
        run(sim, STEP, |step| {
            follow_wearer(step, &cloth, worn_by);
        });
        vertices(sim, &cloth)
    };
    let mut rest = Vec::new();
    let mut lay = false;
    for _ in 0..240 {
        rest = step(&mut sim);
        let pair = [&cloth, &ground].map(BodyId::bits);
        lay |= sim
            .touches()
            .flatten()
            .any(|touch| touch.sides.map(|side| side.body) == pair);
        let heights = rest.iter().map(|corner| corner.y);
        let lowest = heights.fold(f64::INFINITY, f64::min);
        // The torso falls this much farther in a step than expected before it, and the cloth goes along.
        let farther = 9.81 * f64::from(STEP * STEP);
        assert!(
            lowest > GROUND - farther - 1e-4,
            "{lowest} is in the ground"
        );
    }
    assert_eq!(step(&mut sim), rest, "it keeps moving");
    assert!(lay, "the cloth never touched the ground");

    // What comes up under a corner moves it, although the torso sleeps on.
    let world = sim.world_mut();
    world.set_linear_velocity(&ball, Vec3::Y).unwrap();
    let furthest = (0..7).map(|_| step(&mut sim)[3].distance(rest[3]));
    let furthest = furthest.fold(0.0, f64::max);
    assert!(!sim.world().is_active(wearer.body(0).unwrap()));
    assert!(furthest > 5e-3, "{furthest}");

    // The world goes back to when the torso was up there, and the cloth goes along.
    sim.world_mut().restore_state(&mut start).unwrap();
    sim.resync();
    for (at, to) in step(&mut sim).iter().zip(points) {
        let off = at.distance(to.as_dvec3());
        assert!(off < 0.02, "{at} is worn at {to}");
    }
}
