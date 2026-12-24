//! What soft bodies hang from.

use orr::math::{Affine3, DAffine3, DVec3, Quat, Vec3};
use orr_jolt::jolt::{
    BodyId, BodySettings, Motion, MotionQuality, Real, Shape, SoftBodyConstraints,
    SoftBodySettings, SoftBodyVertex, World, WorldState,
};
use orr_jolt::{Simulation, SimulationDesc, SkinnedVertex, skinned_mesh};

const STEP: f32 = 1.0 / 60.0;
/// Vertices along each side of the cloth, and m between them.
const SIDE: u32 = 9;
const SPACING: f32 = 0.1;

fn real(v: DVec3) -> [Real; 3] {
    v.to_array().map(|x| x as Real)
}

/// The vertices and triangles of a cloth that hangs down from its first row, which is along X. Its
/// front is on the side of +Z.
fn sheet() -> (Vec<SoftBodyVertex>, Vec<[u32; 3]>) {
    let vertices = (0..SIDE * SIDE).map(|i| {
        let at = Vec3::new((i % SIDE) as f32, -((i / SIDE) as f32), 0.0) * SPACING;
        SoftBodyVertex::new(at, 100.0)
    });
    let corners = (0..SIDE - 1).flat_map(|y| (0..SIDE - 1).map(move |x| y * SIDE + x));
    let triangles = corners.flat_map(|i| {
        let [right, below] = [i + 1, i + SIDE];
        [[i, below, right], [right, below, below + 1]]
    });
    (vertices.collect(), triangles.collect())
}

fn cloth(world: &World, top: DVec3) -> BodyId {
    let (vertices, triangles) = sheet();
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

#[test]
fn a_cloth_falls_through_what_it_passes_through() {
    let world = World::new();
    let slab = Shape::cuboid([2.0, 0.2, 2.0]).unwrap();
    let [upper, lower] = [-2.0, -4.0].map(|y| {
        let settings = BodySettings::new([0.0, y, 0.0], Motion::Static);
        world.add_body(&slab, settings).unwrap()
    });
    let (mut vertices, triangles) = sheet();
    for vertex in &mut vertices {
        // Lying down.
        let [x, y, z] = vertex.position.to_array();
        vertex.position = Vec3::new(x, z, y);
    }
    let cloths = [0.5, -0.5].map(|z| {
        let cloth = world.add_cloth([-0.4, 0.0, z], &vertices, &triangles);
        cloth.unwrap()
    });
    let mut simulation = Simulation::new(world, SimulationDesc::default());
    let run = |simulation: &mut Simulation, steps: u32| {
        for _ in 0..steps {
            simulation.advance(STEP, |_| {}).unwrap();
        }
    };
    let lie = |simulation: &mut Simulation, on: [&BodyId; 2]| {
        for (cloth, slab) in cloths.iter().zip(on) {
            let top = simulation.pose(slab).0.y + 0.2;
            for at in self::vertices(simulation, cloth) {
                assert!((-0.02..0.05).contains(&(at.y - top)), "{at} lies on {top}");
            }
        }
    };
    simulation.pass_through(&cloths[0], [&upper]);
    run(&mut simulation, 180);
    lie(&mut simulation, [&lower, &upper]);

    // One that fell asleep there drops as well.
    simulation.world_mut().deactivate(&cloths[1]);
    simulation.pass_through(&cloths[1], [&upper]);
    run(&mut simulation, 180);
    lie(&mut simulation, [&lower, &lower]);
}

#[test]
fn a_fast_body_passes_through_a_cloth() {
    let mut world = World::new();
    world.set_gravity([0.0; 3]).unwrap();
    let cloth = cloth(&world, DVec3::new(-0.4, 0.4, 0.0));
    let ball = Shape::sphere(0.05).unwrap();
    let settings = BodySettings {
        motion_quality: MotionQuality::LinearCast,
        ..BodySettings::new([0.0, 0.0, 1.0], Motion::Dynamic)
    };
    let ball = world.add_body(&ball, settings).unwrap();
    let speed = Vec3::new(0.0, 0.0, -60.0);
    world.set_linear_velocity(&ball, speed).unwrap();
    let mut simulation = Simulation::new(world, SimulationDesc::default());
    simulation.pass_through(&cloth, [&ball]);
    for _ in 0..5 {
        simulation.advance(STEP, |_| {}).unwrap();
    }
    let end = simulation.world().linear_velocity(&ball);
    assert!(end.z < -55.0, "{end}");
    for at in vertices(&mut simulation, &cloth) {
        assert!(at.z.abs() < 1e-3, "{at}");
    }
}

#[test]
fn a_skinned_cloth_stays_near_the_joints_and_out_of_what_it_covers() {
    const REACH: f32 = 0.15;
    const BACKSTOP: f32 = 0.02;
    let (sheet, triangles) = sheet();
    // One joint at the top, and one halfway down that bends.
    let binds = [0.0, -0.4].map(|y| Affine3::from_translation(Vec3::new(0.4, y, 0.0)));
    let skin = (0..SIDE * SIDE).map(|vertex| {
        let row = vertex / SIDE;
        let lower = row as f32 / (SIDE - 1) as f32;
        SkinnedVertex {
            joints: match row {
                0 => [(0, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)],
                _ => [(1, lower), (0, 1.0 - lower), (0, 0.0), (0, 0.0)],
            },
            max_distance: if row == 0 { 0.0 } else { REACH },
            backstop: Some(BACKSTOP),
        }
    });
    let skin = skin.collect::<Vec<_>>();
    let inverse_binds = binds.map(|bind| bind.inverse());
    let mesh = skinned_mesh(
        &sheet,
        &triangles,
        SoftBodyConstraints::default(),
        &inverse_binds,
        &skin,
    );
    let world = World::new();
    let settings = SoftBodySettings::new([9.0; 3]);
    let cloth = world.add_soft_body(&mesh.unwrap(), settings).unwrap();
    let mut simulation = Simulation::new(world, SimulationDesc::default());

    let place = |z: f64| {
        DAffine3::from_rotation_translation(Quat::from_rotation_y(0.5).as_dquat(), DVec3::Z * z)
    };
    let pose = |bend: f32| {
        let bend = Affine3::from_rotation_x(bend);
        [binds[0], binds[0] * bend * inverse_binds[0] * binds[1]]
    };
    // Where the joints have each vertex.
    let skinned = |place: DAffine3, pose: &[Affine3; 2]| {
        let at = sheet.iter().zip(&skin).map(|(vertex, skin)| {
            let at = Vec3::from(vertex.position.to_array());
            let on = |&(joint, weight): &(u32, f32)| {
                let joint = joint as usize;
                weight * (pose[joint] * inverse_binds[joint]).transform_point3(at)
            };
            let at = skin.joints.iter().map(on).sum::<Vec3>();
            place.transform_point3(at.as_dvec3())
        });
        at.collect::<Vec<_>>()
    };

    // The world goes back to before anything said where the joints are.
    let mut state = WorldState::new();
    simulation.world_mut().save_state(&mut state);
    for _ in 0..2 {
        let skin = |step: &mut orr_jolt::Step<'_>| {
            step.skin(&cloth, place(0.0), &pose(0.0)).unwrap();
        };
        simulation.advance(STEP, skin).unwrap();
        let now = vertices(&mut simulation, &cloth);
        for (at, to) in now.iter().zip(skinned(place(0.0), &pose(0.0))) {
            assert!(at.distance(to) < 0.05, "{at} was placed at {to}");
        }
        simulation.world_mut().restore_state(&mut state).unwrap();
        simulation.resync();
    }

    // Forward, then back, faster than it falls into place.
    let (mut z, mut bend) = (0.0_f64, 0.0);
    let (mut behind, mut ahead) = (0.0_f64, 0.0_f64);
    for step in 0..240 {
        let way = if step < 120 { 0.05 } else { -0.05 };
        simulation
            .advance(STEP, |step| {
                z += way;
                bend = (z * 3.0).sin() as f32 * 0.5;
                step.skin(&cloth, place(z), &pose(bend)).unwrap();
            })
            .unwrap();
        let expected = skinned(place(z), &pose(bend));
        let front = |i: usize| {
            let side = SIDE as usize;
            let (x, y) = (i % side, i / side);
            let [left, right] = [x.max(1) - 1, (x + 1).min(side - 1)].map(|x| y * side + x);
            let [above, below] = [y.max(1) - 1, (y + 1).min(side - 1)].map(|y| y * side + x);
            let down = expected[below] - expected[above];
            down.cross(expected[right] - expected[left]).normalize()
        };
        let now = vertices(&mut simulation, &cloth);
        for (i, (at, to)) in now.iter().zip(&expected).enumerate() {
            let (off, reach) = (*at - *to, f64::from(REACH));
            if i < SIDE as usize {
                assert!(off.length() < 1e-4, "{at} is held at {to}");
                continue;
            }
            assert!(off.length() < 1.2 * reach, "{at} got away from {to}");
            behind = behind.max(-off.dot(front(i)));
            ahead = ahead.max(off.dot(front(i)));
        }
    }
    let backstop = f64::from(BACKSTOP);
    assert!(
        behind < 1.5 * backstop && ahead > 5.0 * backstop,
        "{behind} {ahead}"
    );

    // It sleeps once the joints are still, until they aren't.
    let hold = |simulation: &mut Simulation, z: f64| {
        let skin = |step: &mut orr_jolt::Step<'_>| {
            step.skin(&cloth, place(z), &pose(0.0)).unwrap();
        };
        simulation.advance(STEP, skin).unwrap();
        simulation.world().is_active(&cloth)
    };
    let sleeps = |simulation: &mut Simulation, z| (0..1200).any(|_| !hold(simulation, z));
    assert!(sleeps(&mut simulation, z));
    let mut state = WorldState::new();
    simulation.world_mut().save_state(&mut state);
    let on = z + 0.01;
    assert!(hold(&mut simulation, on));

    // The joints stay ahead when the world goes back.
    assert!(sleeps(&mut simulation, on));
    let world = simulation.world_mut();
    world.restore_state(&mut state).unwrap();
    simulation.resync();
    assert!(hold(&mut simulation, on));
    let now = vertices(&mut simulation, &cloth);
    let to = skinned(place(on), &pose(0.0));
    assert!(
        now[0].distance(to[0]) < 1e-4,
        "{} is held at {}",
        now[0],
        to[0]
    );

    // Elsewhere at once.
    let there = place(1000.0);
    let placed = simulation.place_skinned(&cloth, there, &pose(0.3));
    placed.unwrap();
    let now = vertices(&mut simulation, &cloth);
    for (at, to) in now.iter().zip(skinned(there, &pose(0.3))) {
        assert!(at.distance(to) < 1e-3, "{at} was placed at {to}");
    }
}
