//! What soft bodies hang from.

use orr::math::{DVec3, Quat, Vec3};
use orr_jolt::jolt::{BodyId, BodySettings, Motion, Real, Shape, SoftBodyVertex, World};
use orr_jolt::{Simulation, SimulationDesc};

const STEP: f32 = 1.0 / 60.0;
/// Vertices along each side of the cloth, and m between them.
const SIDE: u32 = 9;
const SPACING: f32 = 0.1;

fn real(v: DVec3) -> [Real; 3] {
    v.to_array().map(|x| x as Real)
}

/// Hangs down from `top`, its first row, along X.
fn cloth(world: &World, top: DVec3) -> BodyId {
    let vertices = (0..SIDE * SIDE).map(|i| {
        let at = Vec3::new((i % SIDE) as f32, -((i / SIDE) as f32), 0.0) * SPACING;
        SoftBodyVertex::new(at, 100.0)
    });
    let corners = (0..SIDE - 1).flat_map(|y| (0..SIDE - 1).map(move |x| y * SIDE + x));
    let triangles = corners.flat_map(|i| {
        let [right, below] = [i + 1, i + SIDE];
        [[i, below, right], [right, below, below + 1]]
    });
    let (vertices, triangles) = (vertices.collect::<Vec<_>>(), triangles.collect::<Vec<_>>());
    world.add_cloth(real(top), &vertices, &triangles).unwrap()
}

/// Where the world has the vertices of `body`.
fn vertices(simulation: &mut Simulation, body: &BodyId) -> Vec<DVec3> {
    let (position, rotation) = simulation.pose(body);
    let read = simulation.world_mut().with_soft_body_vertices(body, |v| {
        let at = |at: [f32; 3]| position + (rotation * Vec3::from(at)).as_dvec3();
        v.iter().map(|v| at(v.position)).collect()
    });
    read.unwrap()
}

#[test]
fn a_cloth_hangs_from_a_body_that_moves_and_turns() {
    let world = World::new();
    let start = DVec3::new(0.0, 10.0, 0.0);
    let pole = Shape::cuboid([0.5, 0.05, 0.05]).unwrap();
    let pole = world
        .add_body(&pole, BodySettings::new(real(start), Motion::Kinematic))
        .unwrap();
    let below = DVec3::new(-0.4, -0.1, 0.0);
    let cloth = cloth(&world, start + below);
    let mut simulation = Simulation::new(world, SimulationDesc::default());
    let row = (0..SIDE).collect::<Vec<_>>();
    simulation.attach(&cloth, &row, &pole);

    // Around a circle, a turn in 4 s, with the pole along its radius.
    let mut angle = 0.0_f32;
    for _ in 0..240 {
        simulation
            .advance(STEP, |step| {
                angle += 2.0 * std::f32::consts::PI * step.seconds / 4.0;
                let turn = Quat::from_rotation_y(angle);
                let to = start + (turn * Vec3::X - Vec3::X).as_dvec3();
                step.world
                    .move_kinematic(&pole, real(to), turn, step.seconds)
                    .unwrap();
            })
            .unwrap();
        let (position, rotation) = simulation.pose(&pole);
        let now = vertices(&mut simulation, &cloth);
        for (x, at) in now[..row.len()].iter().enumerate() {
            let held = below.as_vec3() + Vec3::X * SPACING * x as f32;
            let to = position + (rotation * held).as_dvec3();
            assert!(at.distance(to) < 1e-3, "{at} is held at {to}");
        }
        // The rest hangs on below, and trails without stretching much.
        let length = f64::from(SPACING) * f64::from(SIDE - 1);
        for x in 0..row.len() {
            let [top, bottom] = [now[x], now[x + row.len() * (row.len() - 1)]];
            assert!(top.distance(bottom) < 1.1 * length, "{top} to {bottom}");
            assert!(bottom.y < top.y - 0.5 * length, "{top} to {bottom}");
        }
    }

    // Without the pole it falls, all of it.
    let before = vertices(&mut simulation, &cloth);
    assert!(simulation.remove_body(&pole));
    for _ in 0..30 {
        simulation.advance(STEP, |_| {}).unwrap();
    }
    let fallen = vertices(&mut simulation, &cloth);
    for (before, after) in before.iter().zip(&fallen) {
        assert!(after.y < before.y - 0.5, "{before} fell to {after}");
    }
}

#[test]
fn a_cloth_wakes_with_the_body_it_hangs_from() {
    let mut world = World::new();
    world.set_gravity([0.0; 3]).unwrap();
    let pole = Shape::cuboid([0.5, 0.05, 0.05]).unwrap();
    let pole = world
        .add_body(&pole, BodySettings::new([0.0; 3], Motion::Dynamic))
        .unwrap();
    let cloth = cloth(&world, DVec3::new(-0.4, -0.1, 0.0));
    let mut simulation = Simulation::new(world, SimulationDesc::default());
    simulation.attach(&cloth, &[0, SIDE - 1], &pole);
    for body in [&pole, &cloth] {
        simulation.world_mut().deactivate(body);
    }
    simulation.advance(STEP, |_| {}).unwrap();
    assert!(!simulation.world().is_active(&cloth));

    let world = simulation.world_mut();
    world.set_linear_velocity(&pole, [0.0, 0.0, 1.0]).unwrap();
    world.activate(&pole);
    for _ in 0..60 {
        simulation.advance(STEP, |_| {}).unwrap();
    }
    let along = simulation.pose(&pole).0.z;
    assert!(along > 0.9, "the cloth doesn't hold it back: {along}");
    let held = vertices(&mut simulation, &cloth)[0].z;
    assert!((held - along).abs() < 1e-2, "{held} is held at {along}");

    simulation.detach(&cloth, &pole);
    let world = simulation.world_mut();
    world.set_linear_velocity(&pole, [0.0, 0.0, 9.0]).unwrap();
    for _ in 0..30 {
        simulation.advance(STEP, |_| {}).unwrap();
    }
    let along = simulation.pose(&pole).0.z;
    let left = vertices(&mut simulation, &cloth)[0].z;
    assert!(left < along - 3.0, "{left} stays behind {along}");
}

#[test]
fn a_cloth_stays_with_a_body_that_hits_something() {
    let world = World::new();
    let wall = Shape::cuboid([0.5, 9.0, 9.0]).unwrap();
    world
        .add_body(&wall, BodySettings::new([2.5, 0.0, 0.0], Motion::Static))
        .unwrap();
    let thrown = Shape::cuboid([0.5; 3]).unwrap();
    let thrown = world
        .add_body(&thrown, BodySettings::new([0.0; 3], Motion::Dynamic))
        .unwrap();
    let below = DVec3::new(-0.4, -0.6, 0.0);
    let cloth = cloth(&world, below);
    let mut simulation = Simulation::new(world, SimulationDesc::default());
    simulation.attach(&cloth, &[0, SIDE - 1], &thrown);
    let world = simulation.world_mut();
    world
        .set_linear_velocity(&thrown, [12.0, 0.0, 0.0])
        .unwrap();
    while simulation.world().linear_velocity(&thrown).x > 6.0 {
        simulation.advance(STEP, |_| {}).unwrap();
        let (position, rotation) = simulation.pose(&thrown);
        let at = vertices(&mut simulation, &cloth)[0];
        let to = position + (rotation * below.as_vec3()).as_dvec3();
        assert!(at.distance(to) < 1e-4, "{at} is held at {to}");
    }
    // Let go of right then, the cloth doesn't fly on through the wall.
    simulation.detach(&cloth, &thrown);
    let world = simulation.world_mut();
    let velocity = world.with_soft_body_vertices(&cloth, |v| v[0].velocity);
    let velocity = Vec3::from(velocity.unwrap());
    assert!(
        velocity.length() < 3.0,
        "{velocity} is the speed it flew at"
    );
}

#[test]
fn a_sleeping_cloth_follows_a_static_body_that_is_moved() {
    let mut world = World::new();
    world.set_gravity([0.0; 3]).unwrap();
    let ball = Shape::sphere(0.05).unwrap();
    let hook = world
        .add_body(&ball, BodySettings::new([0.0; 3], Motion::Static))
        .unwrap();
    let passing = BodySettings {
        linear_velocity: Vec3::Y,
        ..BodySettings::new([0.0, 5.0, 0.0], Motion::Kinematic)
    };
    let passing = world.add_body(&ball, passing).unwrap();
    let cloth = cloth(&world, DVec3::ZERO);
    let mut simulation = Simulation::new(world, SimulationDesc::default());
    // It doesn't wake for a body that has handed it over.
    simulation.attach(&cloth, &[0], &passing);
    simulation.attach(&cloth, &[0], &hook);
    simulation.advance(STEP, |_| {}).unwrap();
    simulation.world_mut().deactivate(&cloth);
    simulation.advance(STEP, |_| {}).unwrap();
    assert!(!simulation.world().is_active(&cloth));

    simulation
        .teleport(&hook, DVec3::X, Quat::IDENTITY)
        .unwrap();
    simulation.advance(STEP, |_| {}).unwrap();
    assert!(simulation.world().is_active(&cloth));
    let at = vertices(&mut simulation, &cloth)[0];
    assert!(at.distance(DVec3::X) < 1e-4, "{at} is held at the hook");
}

/// Vertices with mass fall when nothing holds them any more, and pinned ones stay.
#[test]
fn vertices_change_hands_and_are_let_go() {
    let world = World::new();
    let hook = Shape::sphere(0.05).unwrap();
    let hooks = [0.0, 1.0].map(|z| {
        let hook = world.add_body(&hook, BodySettings::new([0.0, 0.0, z], Motion::Kinematic));
        hook.unwrap()
    });
    let corners = [(Vec3::ZERO, 0.0), (Vec3::X, 100.0), (Vec3::NEG_Y, 100.0)];
    let corners = corners.map(|(at, inverse_mass)| SoftBodyVertex::new(at, inverse_mass));
    let pinned = world.add_cloth([5.0, 0.0, 0.0], &corners, &[[0, 2, 1]]);
    let pinned = pinned.unwrap();
    let cloth = cloth(&world, DVec3::ZERO);
    let mut simulation = Simulation::new(world, SimulationDesc::default());
    let world = simulation.world_mut();
    let velocity = [0.0, 0.0, 2.0];
    world.set_linear_velocity(&hooks[1], velocity).unwrap();
    let [first, second] = &hooks;
    simulation.attach(&pinned, &[0], second);
    simulation.attach(&cloth, &[0, 0], first);
    simulation.attach(&cloth, &[0], second);
    let run = |simulation: &mut Simulation| {
        for _ in 0..30 {
            simulation.advance(STEP, |_| {}).unwrap();
        }
        [&cloth, &pinned].map(|body| vertices(simulation, body)[0])
    };
    let [held, moved] = run(&mut simulation);
    assert!(
        held.distance(DVec3::Z) < 1e-3,
        "{held} moves with the second"
    );
    assert!((moved.z - 1.0).abs() < 1e-3, "{moved} moves with it too");

    simulation.detach(&cloth, second);
    simulation.detach(&pinned, second);
    let [fallen, still] = run(&mut simulation);
    assert!(fallen.y < held.y - 0.5, "{fallen} falls");
    assert!(still.distance(moved) < 1e-4, "{still} stays at {moved}");
}
