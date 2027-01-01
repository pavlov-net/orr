//! What a simulation reports of bodies that touch, against hits with a known answer.

use orr::math::{DVec3, Quat, Vec3};
use orr_jolt::jolt::{
    BodyId, BodySettings, Motion, MotionQuality, Real, Shape, SoftBodyVertex, World,
};
use orr_jolt::{Simulation, SimulationDesc, Touch};

const STEP: f32 = 1.0 / 60.0;
const GRAVITY: f32 = 9.81;
/// Of the floor, whose top is at y = 0.
const FLOOR: u32 = 7;

#[track_caller]
fn assert_near(a: f32, b: f32, tolerance: f32) {
    assert!((a - b).abs() <= tolerance, "{a} is not near {b}");
}

fn simulation() -> (Simulation, BodyId) {
    let mut world = World::new();
    world.set_gravity(Vec3::NEG_Y * GRAVITY).unwrap();
    let floor = Shape::cuboid([20.0, 1.0, 20.0]).unwrap();
    let floor = floor.with_material(FLOOR).unwrap();
    let floor = world
        .add_body(&floor, BodySettings::new([0.0, -1.0, 0.0], Motion::Static))
        .unwrap();
    (
        Simulation::new(
            world,
            SimulationDesc {
                touches: true,
                ..SimulationDesc::default()
            },
        ),
        floor,
    )
}

/// Something at a height, with a mass.
fn add(simulation: &Simulation, shape: &Shape, y: f64, mass: f32) -> BodyId {
    let settings = BodySettings {
        mass: Some(mass),
        ..BodySettings::new([0.0, y as Real, 0.0], Motion::Dynamic)
    };
    simulation.world().add_body(shape, settings).unwrap()
}

fn step(simulation: &mut Simulation) -> Vec<Touch> {
    simulation.advance(1.001 * STEP, |_| {}).unwrap();
    simulation.touches().flatten().copied().collect()
}

/// The touches of two bodies, seen from `a`: what it does to `b`, and how `b` moves past it.
fn between(touches: &[Touch], a: &BodyId, b: &BodyId) -> Vec<Touch> {
    let pair = [a, b].map(BodyId::bits);
    let touches = touches.iter().filter_map(|&touch| {
        let bodies = touch.sides.map(|side| side.body);
        if bodies == pair {
            return Some(touch);
        }
        let [x, y] = touch.sides;
        (bodies == [pair[1], pair[0]]).then_some(Touch {
            sides: [y, x],
            normal: -touch.normal,
            slide: -touch.slide,
            turning: -touch.turning,
            ..touch
        })
    });
    touches.collect()
}

fn impulse(touches: &[Touch]) -> Vec3 {
    touches
        .iter()
        .map(|touch| touch.impulse * touch.normal)
        .sum()
}

#[test]
fn a_hit_is_as_hard_as_what_stops_it() {
    let (mut simulation, floor) = simulation();
    let cube = Shape::cuboid([0.5; 3]).unwrap();
    let cube = add(&simulation, &cube, 2.5, 3.0);
    let mut total = Vec3::ZERO;
    let mut hits = Vec::new();
    const STEPS: u32 = 50;
    for _ in 0..STEPS {
        let before = simulation.world().linear_velocity(&cube);
        for touch in between(&step(&mut simulation), &cube, &floor) {
            hits.push((touch, before));
            total += impulse(&[touch]);
        }
    }
    // The floor took all of what gravity gave it.
    let given = 3.0 * GRAVITY * STEP * STEPS as f32;
    assert!(
        total.distance(Vec3::NEG_Y * given) < 0.03 * given,
        "{total}"
    );

    let (first, before) = hits[0];
    assert_near(first.approach, -before.y, 1e-4);
    assert!(first.approach > 5.0, "{first:?}");
    assert!(first.position.distance(DVec3::ZERO) < 0.15, "{first:?}");
    let materials = first.sides.map(|side| side.material);
    assert_eq!(materials, [None, Some(FLOOR)]);
    // At rest, it holds the weight.
    let (last, _) = hits[hits.len() - 1];
    assert_near(last.approach, 0.0, 1e-3);
    assert_near(last.impulse, 3.0 * GRAVITY * STEP, 1e-2);
}

#[test]
fn what_holds_a_stack_has_its_whole_weight() {
    let (mut simulation, floor) = simulation();
    let cube = Shape::cuboid([0.5; 3]).unwrap();
    let cubes = [0.5, 1.5, 2.5].map(|y| add(&simulation, &cube, y, 2.0));
    let touches = (0..20).map(|_| step(&mut simulation)).last().unwrap();
    for (below, above, held) in [
        (&floor, &cubes[0], 3.0),
        (&cubes[0], &cubes[1], 2.0),
        (&cubes[1], &cubes[2], 1.0),
    ] {
        let down = impulse(&between(&touches, above, below));
        let weight = held * 2.0 * GRAVITY * STEP;
        assert!(
            down.distance(Vec3::NEG_Y * weight) < 0.02 * weight,
            "{down}"
        );
    }
}

#[test]
fn what_slides_and_what_rolls_differ() {
    let (mut simulation, floor) = simulation();
    let plate = Shape::cuboid([5.0, 0.5, 5.0]).unwrap();
    let plate = add(&simulation, &plate, 0.5, 1000.0);
    let [cube, ball] = [
        Shape::cuboid([0.5; 3]).unwrap(),
        Shape::sphere(0.5).unwrap(),
    ];
    let cube = add(&simulation, &cube, 1.5, 1.0);
    let ball = add(&simulation, &ball, 1.5, 1.0);
    let world = simulation.world_mut();
    world.set_position(&ball, [0.0, 1.5, 3.0]).unwrap();
    // The plate moves under both of them.
    world.set_linear_velocity(&plate, Vec3::X).unwrap();
    world.set_linear_velocity(&cube, Vec3::X * 4.0).unwrap();
    world.set_linear_velocity(&ball, Vec3::X * 4.0).unwrap();
    world
        .set_angular_velocity(&ball, Vec3::NEG_Z * 6.0)
        .unwrap();
    let touches = step(&mut simulation);
    let one = |on: &BodyId, body: &BodyId| {
        let touches = between(&touches, on, body);
        let [touch] = touches[..] else {
            panic!("{touches:?}")
        };
        assert!(touch.normal.distance(Vec3::Y) < 1e-3, "{touch:?}");
        touch
    };
    let slid = one(&plate, &cube);
    assert!(slid.slide.distance(Vec3::X * 3.0) < 1e-2, "{slid:?}");
    assert_eq!(slid.turning, Vec3::ZERO);
    let rolled = one(&plate, &ball);
    assert!(rolled.slide.length() < 5e-2, "{rolled:?}");
    assert!(
        rolled.turning.distance(Vec3::NEG_Z * 6.0) < 1e-3,
        "{rolled:?}"
    );
    let under = one(&floor, &plate);
    assert!(under.slide.distance(Vec3::X) < 1e-2, "{under:?}");
}

/// A ball of 0.1 kg that Jolt sweeps along its way.
fn add_bullet(simulation: &mut Simulation, at: [Real; 3], velocity: Vec3) -> BodyId {
    let ball = Shape::sphere(0.05).unwrap();
    let settings = BodySettings {
        mass: Some(0.1),
        motion_quality: MotionQuality::LinearCast,
        ..BodySettings::new(at, Motion::Dynamic)
    };
    let world = simulation.world_mut();
    let ball = world.add_body(&ball, settings).unwrap();
    world.set_linear_velocity(&ball, velocity).unwrap();
    ball
}

#[test]
fn a_bullet_hits_with_its_momentum() {
    let (mut simulation, floor) = simulation();
    let speed = Vec3::new(100.0, -300.0, 0.0);
    let ball = add_bullet(&mut simulation, [0.0, 3.0, 0.0], speed);
    let world = simulation.world_mut();
    // Its lowest point moves 2 m/s faster than the ball.
    world.set_angular_velocity(&ball, Vec3::Z * 40.0).unwrap();
    let touches = between(&step(&mut simulation), &ball, &floor);
    let [hit] = touches[..] else {
        panic!("{touches:?}")
    };
    // Jolt leaves a gap of a few millimeters.
    assert_near(hit.approach, 300.0, 0.3);
    assert_near(hit.impulse, 0.1 * 300.0, 0.03);
    // It sinks in by up to a quarter of its radius.
    assert!(hit.slide.distance(Vec3::X * -102.0) < 0.6, "{hit:?}");
    assert!(hit.normal.distance(Vec3::NEG_Y) < 1e-3, "{hit:?}");
    assert_eq!(hit.sides[1].material, Some(FLOOR));
}

/// Vertices along each side of a cloth of 0.8 m. Each has 0.01 kg.
const SIDE: u32 = 9;

/// A level cloth with a corner at `at`.
fn add_cloth(simulation: &Simulation, at: [Real; 3], held: bool) -> BodyId {
    let vertices = (0..SIDE * SIDE).map(|i| {
        let [x, z] = [i % SIDE, i / SIDE];
        let edge = [x, z].iter().any(|i| i % (SIDE - 1) == 0);
        let inverse_mass = if held && edge { 0.0 } else { 100.0 };
        SoftBodyVertex::new(Vec3::new(x as f32, 0.0, z as f32) * 0.1, inverse_mass)
    });
    let corners = (0..SIDE - 1).flat_map(|z| (0..SIDE - 1).map(move |x| z * SIDE + x));
    let triangles = corners.flat_map(|i| {
        let [right, next] = [i + 1, i + SIDE];
        [[i, next, right], [right, next, next + 1]]
    });
    let (vertices, triangles) = (vertices.collect::<Vec<_>>(), triangles.collect::<Vec<_>>());
    let world = simulation.world();
    world.add_cloth(at, &vertices, &triangles).unwrap()
}

#[test]
fn a_cloth_lies_on_the_floor_with_its_weight() {
    let (mut simulation, floor) = simulation();
    let cloth = add_cloth(&simulation, [0.0, 1.0, 0.0], false);
    let turn = Quat::from_rotation_y(0.5);
    simulation.teleport(&cloth, DVec3::Y, turn).unwrap();

    let mut total = Vec3::ZERO;
    let mut first = None;
    let mut last = None;
    const STEPS: u32 = 50;
    for _ in 0..STEPS {
        let touches = between(&step(&mut simulation), &cloth, &floor);
        assert!(touches.len() <= 1, "{touches:?}");
        total += impulse(&touches);
        first = first.or_else(|| touches.first().copied());
        last = touches.first().copied();
    }
    let weight = 0.01 * (SIDE * SIDE) as f32 * GRAVITY * STEP;
    let given = weight * STEPS as f32;
    assert!(
        total.distance(Vec3::NEG_Y * given) < 0.05 * given,
        "{total}"
    );
    let first = first.unwrap();
    assert_near(first.approach, (2.0 * GRAVITY).sqrt(), 0.2);
    assert_eq!(first.sides.map(|side| side.material), [None, Some(FLOOR)]);
    let last = last.unwrap();
    assert!(last.normal.distance(Vec3::NEG_Y) < 1e-3, "{last:?}");
    assert_near(last.impulse, weight, 0.05 * weight);
    assert_near(last.approach, 0.0, 1e-2);
    let (center, _) = simulation.pose(&cloth);
    assert!(last.position.distance(center) < 0.02, "{last:?}");
}

#[test]
fn a_cloth_carries_what_lies_on_it() {
    let (mut simulation, _) = simulation();
    let cloth = add_cloth(&simulation, [-0.4, 1.0, -0.4], true);
    let ball = Shape::sphere(0.2).unwrap();
    let ball = add(&simulation, &ball, 1.25, 1.0);
    let mut total = Vec3::ZERO;
    const STEPS: u32 = 120;
    for _ in 0..STEPS {
        total += impulse(&between(&step(&mut simulation), &cloth, &ball));
    }
    let end = simulation.world().linear_velocity(&ball);
    let given = Vec3::Y * GRAVITY * STEP * STEPS as f32 + end;
    assert!(
        total.distance(given) < 0.05 * given.length(),
        "{total} of {given}"
    );
}

#[test]
fn a_cloth_over_a_ball_pushes_it_from_each_side() {
    let (mut simulation, _) = simulation();
    let cloth = add_cloth(&simulation, [-0.4, 1.35, -0.4], false);
    let ball = Shape::sphere(0.3).unwrap();
    let settings = BodySettings::new([0.0, 1.0, 0.0], Motion::Static);
    let ball = simulation.world().add_body(&ball, settings).unwrap();
    let steps = (0..60).map(|_| between(&step(&mut simulation), &cloth, &ball));
    let steps = steps.collect::<Vec<_>>();
    let last = steps.last().unwrap();
    assert!(last.len() > 2, "{last:?}");
    let weight = Vec3::NEG_Y * 0.01 * (SIDE * SIDE) as f32 * GRAVITY * STEP;
    let sum = impulse(last);
    assert!(sum.distance(weight) < 0.05 * weight.length(), "{sum}");
}

#[test]
fn a_cloth_takes_a_bullet_and_the_wind() {
    let (mut simulation, floor) = simulation();
    let cloth = add_cloth(&simulation, [-0.4, 0.0, -0.4], false);
    for _ in 0..5 {
        step(&mut simulation);
    }
    // Presses it on the floor.
    let wind = Vec3::NEG_Y * 20.0;
    simulation
        .advance(1.001 * STEP, |step| {
            step.world.add_force(&cloth, wind).unwrap();
        })
        .unwrap();
    let touches = simulation.touches().flatten().copied().collect::<Vec<_>>();
    let weight = 0.01 * (SIDE * SIDE) as f32 * GRAVITY;
    let pressed = impulse(&between(&touches, &cloth, &floor));
    assert_near(-pressed.y, (weight + 20.0) * STEP, 0.01);

    let cloth = add_cloth(&simulation, [-0.4, 3.0, -0.4], true);
    let speed = Vec3::NEG_Y * 100.0;
    // Jolt also reports that it sweeps the first one into the other, which the cloth stops before.
    let behind = add_bullet(&mut simulation, [0.05, 3.5, 0.03], speed * 2.0);
    let ball = add_bullet(&mut simulation, [0.05, 3.2, 0.03], speed);
    let all = step(&mut simulation);
    assert!(between(&all, &behind, &ball).is_empty(), "{all:?}");
    let touches = between(&all, &cloth, &ball);
    let change = simulation.world().linear_velocity(&ball) - speed;
    let hit = impulse(&touches);
    let took = 0.1 * change.y;
    assert!(took > 0.1, "{took}");
    assert_near(hit.y, took, 0.1 * took);
}
