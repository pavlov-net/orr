//! What lies at points of orr_terrain's ground over the land of `land/`, each asked for by itself.

use bytemuck::Zeroable;
use orr_gpu::{Hazards, MemoryKind, QueueKind, Stages};
use orr_terrain::gpu::{Beds, GroundGpu, GroundLayer};
use tests::gpu::{assert_clean, device, pipeline, upload, wait};
use tests::terrain::linked_ground;
use tests::terrain::shaders::ground_points::{self, ABOUT, Lies, Root};

/// Points along a line, whole workgroups of them.
const POINTS: u32 = 1 << 14;

/// What lies at `POINTS` points of a ground of `layers` whose origin is `high` m up in the world: from
/// x = `from` m on `along` m apart, their noise `up` m higher each, the land mixed as `mixed` says.
fn line(
    layers: &[GroundLayer],
    mixed: f32,
    high: i32,
    from: f32,
    along: f32,
    up: f32,
) -> Vec<Lies> {
    let d = device();
    let place = upload(&[[0.0, 0.0, 0.0, mixed]], "place");
    let table = upload(layers, "layers");
    let ground = upload(
        &[GroundGpu {
            land: place.gpu().address().0,
            layers: table.gpu(),
            origin_y: high,
            soft: 0.002,
            broad: 1.0,
            stands: 2.0,
            ..GroundGpu::zeroed()
        }],
        "ground",
    );
    let points: Vec<[f32; 4]> = (0..POINTS)
        .map(|i| [from + along * i as f32, 3.3, 0.002, up * i as f32])
        .collect();
    let points = upload(&points, "points");
    let out = d
        .gpu_malloc::<Lies>(MemoryKind::Readback, u64::from(POINTS), "lies")
        .unwrap();
    let root = upload(
        &[Root {
            ground: ground.gpu(),
            points: points.gpu(),
            out: out.gpu(),
            _pad: 0,
        }],
        "root",
    );
    let module = linked_ground::KERNELS
        .module(&ground_points::MODULE)
        .unwrap();
    let p = pipeline(module, "main");
    let render = d.queue(QueueKind::Render).unwrap();
    let mut list = render.command_list().unwrap();
    list.dispatch(&p, root.gpu(), [POINTS / 64, 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    wait(render.submit(vec![list], &[]).unwrap());
    out.as_slice().unwrap().to_vec()
}

/// The most that `of` changes by from one point to the next.
fn most_step(lies: &[Lies], of: impl Fn(&Lies) -> f32) -> f32 {
    let steps = lies.windows(2).map(|w| (of(&w[1]) - of(&w[0])).abs());
    steps.fold(0.0, f32::max)
}

/// A field's blades stand on the ground as densely as the ground takes them to from afar, rooted within
/// `off` m of it where the last of them stand and the closer to it the more there are.
fn assert_grass_agrees(lies: &[Lies], off: f32) {
    for l in lies {
        let [far, near, above] = [l.grass_far, l.grass, l.grass_above];
        // The far one is kept with a vertex in few bits, but not here.
        assert!(
            (far - near).abs() < 1e-3,
            "{near} of the grass near, {far} far off"
        );
        let apart = (above - l.up).abs();
        assert!(
            near <= 0.0 || apart < off * (1.0 - near) + 1e-3,
            "{near} of the grass rooted {apart} m off the ground"
        );
    }
    let some = lies.iter().filter(|l| l.grass > 0.5).count();
    assert!(some > 100, "grass at {some} points");
}

/// The blocks of one bedrock pass into those of another without a step, and grass grows only between
/// them.
#[test]
fn two_bedrocks_meet_without_a_step() {
    let rock = GroundLayer {
        beds: Beds {
            per_meter: 2.0,
            joints: 1.0,
            depth: 0.8,
            worn: 0.2,
            ..Beds::zeroed()
        },
        ..GroundLayer::zeroed()
    };
    let plain = GroundLayer::zeroed();
    let lies = line(
        &[plain, plain, rock, rock],
        1.0,
        0,
        -15.0,
        10.0 / POINTS as f32,
        0.0,
    );
    let deepest = lies.iter().map(|l| l.stands).fold(0.0, f32::min);
    let highest = lies.iter().map(|l| l.stands).fold(0.0, f32::max);
    let step = most_step(&lies, |l| l.stands);
    assert!(highest - deepest > 0.3, "{deepest} m to {highest} m");
    assert!(step < 0.02, "a step of {step} m");
    // A quarter of the blocks' depth.
    assert_grass_agrees(&lies, 0.25 * rock.beds.depth);
    assert_clean();
}

/// Stones take no more of the ground from any layer than they cover, whether the layer they are of lies
/// there too or not, and stand in level water.
#[test]
fn stones_take_what_they_cover_of_the_ground_and_stand_in_level_water() {
    // Of the layers (`land.slang`), and none of a fifth.
    const SHARES: [f32; 5] = [0.3, 0.3, 0.25, 0.15, 0.0];
    // On level land, and on a hillside that the water ends at.
    for (of, from) in [(3, -21.0), (4, -21.0), (4, 1.0)] {
        let soil = GroundLayer {
            stones: 0.6,
            stone_size: 0.7,
            stone_layer: of,
            ..GroundLayer::zeroed()
        };
        let mut layers = [GroundLayer::zeroed(); 5];
        layers[0] = soil;
        let lies = line(&layers, 2.0, 0, from, 20.0 / POINTS as f32, 0.0);
        for l in &lies {
            let fifth = 1.0 - l.shares.iter().sum::<f32>();
            let shares = l.shares.into_iter().chain([fifth]);
            for (layer, (share, bare)) in shares.zip(SHARES).enumerate() {
                assert!(
                    (share - bare).abs() < l.stone + 1e-3,
                    "stones of layer {of}: layer {layer} has {share} where a stone covers {}",
                    l.stone
                );
            }
            assert!((l.water - 0.05).abs() < 1e-5, "water at {} m", l.water);
        }
        assert_grass_agrees(&lies, 0.0);
        let covered = |from: f32, to: f32| {
            let there = lies.iter().filter(|l| l.stone > from && l.stone <= to);
            there.count()
        };
        let (whole, edge) = (covered(0.9, 1.0), covered(0.0, 0.1));
        assert!(
            whole > 100 && edge > 10,
            "{whole} points on stones, {edge} at an edge"
        );
        let highest = lies.iter().map(|l| l.stands).fold(0.0, f32::max);
        assert!(highest > 0.02, "stones {highest} m high");
    }
    assert_clean();
}

/// What measures the ground finds every stone near a point, also where few lie, and none smaller than
/// it is.
#[test]
fn no_stone_is_missed_where_the_ground_is_measured() {
    let mut layers = [GroundLayer::zeroed(); 4];
    layers[0] = GroundLayer {
        stones: 0.3,
        stone_size: 0.7,
        stone_layer: 1,
        ..GroundLayer::zeroed()
    };
    let apart = 0.025;
    let lies = line(&layers, 2.0, 0, -201.0, apart, 0.0);
    let about = (ABOUT / apart) as usize - 1;
    let mut found = 0;
    for (i, l) in lies.iter().enumerate().filter(|(_, l)| l.stone > 0.0) {
        let near = &lies[i.saturating_sub(about)..(i + about).min(lies.len())];
        // None is higher than this much of what the places of its size are apart.
        let least = l.stands / 0.83;
        assert!(
            near.iter().all(|n| n.stones_apart > least),
            "a stone {} m high at point {i} is not found",
            l.stands
        );
        found += 1;
    }
    let free = lies.iter().filter(|l| l.stones_apart == 0.0).count();
    assert!(
        found > 100 && free > 1000,
        "{found} points on stones, {free} away from them"
    );
    assert_clean();
}

/// Noise over the ground changes as smoothly thousands of km up as anywhere.
#[test]
fn noise_is_smooth_far_from_the_worlds_zero() {
    let plain = GroundLayer::zeroed();
    let lies = line(&[plain; 4], 2.0, 4_000_000, -15.0, 0.0, 0.001);
    let least = lies.iter().map(|l| l.noise).fold(f32::MAX, f32::min);
    let most = lies.iter().map(|l| l.noise).fold(f32::MIN, f32::max);
    let step = most_step(&lies, |l| l.noise);
    assert!(most - least > 0.1, "{least} to {most}");
    assert!(step < 0.002, "a step of {step}");
    assert_clean();
}
