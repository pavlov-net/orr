//! orr_liquid against closed forms.

use std::f32::consts::{PI, TAU};

use orr::gpu::{Hazards, Stages};
use orr::lighting::SceneLightingSettings;
use orr::math::{DVec3, Vec3};
use orr::scene::SceneDesc;
use orr::{FrameDesc, Renderer};
use orr_liquid::{Cavity, Fluid, Forces, Liquid, LiquidDesc, Stream};
use tests::gpu::{assert_clean, device, readback, wait};
use tests::renderer::{renderer_desc, time};

const GLASS: Cavity = Cavity {
    radius: 0.035,
    floor_radius: 0.006,
    rim: 0.1,
    wall: 0.003,
};
const CELL: f32 = 0.002;
const VOLUME: f32 = 0.2e-3;
const GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);
/// A frame, s.
const FRAME: f32 = 1.0 / 60.0;

/// The level of [`VOLUME`] at rest in [`GLASS`], and the height of its middle, m.
fn at_rest() -> (f32, f32) {
    let (mut volume, mut moment, mut y) = (0.0, 0.0, 0.0);
    let dy = 1e-5;
    while volume < VOLUME {
        let up = (GLASS.floor_radius - y).max(0.0);
        let round = (GLASS.floor_radius.powi(2) - up * up).sqrt();
        let slice = PI * (GLASS.radius - GLASS.floor_radius + round).powi(2) * dy;
        volume += slice;
        moment += slice * y;
        y += dy;
    }
    (y, moment / volume)
}

/// Water poured into a glass fills it as high as its volume says, and then sloshes at the pace of a
/// cylinder's first mode.
#[test]
fn water_keeps_its_volume_and_sloshes_at_its_pace() {
    let mut renderer = Renderer::new(device(), renderer_desc()).expect("renderer");
    let scene = renderer
        .create_scene(&SceneDesc::default(), &SceneLightingSettings::default())
        .expect("scene");
    let desc = LiquidDesc {
        fluid: Fluid::WATER,
        cavity: GLASS,
        height: 0.1,
        volume: VOLUME,
        cell: CELL,
        bubbles: 64,
    };
    let mut liquid = Liquid::new(&mut renderer, &desc).expect("the water");
    let most = (VOLUME / (0.5 * CELL).powi(3)).ceil() as u64;
    let read = readback::<[f32; 3]>(most, "particles");
    let (mut frame, scenes) = (0, [scene]);
    // The middle of the water after a frame of steps under `gravity`.
    let mut run = |gravity: Vec3, stream: Option<Stream>| -> DVec3 {
        frame += 1;
        let mut f = renderer
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &scenes,
                display: None,
            })
            .expect("begin frame");
        f.update_scenes(&mut |c| {
            liquid
                .advance(c, FRAME, &mut |_| Forces { gravity, stream })
                .expect("advance");
            c.cmd
                .barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
            let bytes = u64::from(liquid.particles()) * 12;
            c.cmd
                .copy(read.gpu().cast(), liquid.positions().cast(), bytes);
        })
        .expect("update scenes");
        let point = f.end().expect("end frame");
        wait(point);
        let all = &read.as_slice().expect("mapped")[..liquid.particles() as usize];
        let sum: DVec3 = all.iter().map(|p| Vec3::from(*p).as_dvec3()).sum();
        sum / all.len() as f64
    };

    let (level, middle) = at_rest();
    let pour = Stream {
        from: Vec3::new(0.0, 0.075, 0.0),
        radius: 0.028,
        velocity: Vec3::new(0.0, -0.5, 0.0),
    };
    for _ in 0..12 {
        run(GRAVITY, Some(pour));
    }
    for _ in 0..40 {
        run(GRAVITY, None);
    }
    let rest: f64 = (0..20).map(|_| run(GRAVITY, None).y).sum::<f64>() / 20.0;
    assert!(
        (rest / f64::from(middle) - 1.0).abs() < 0.02,
        "the water's middle is {rest} m high, {middle} by its volume"
    );

    for _ in 0..8 {
        run(GRAVITY + 1.5 * Vec3::X, None);
    }
    let x: Vec<f64> = (0..70).map(|_| run(GRAVITY, None).x).collect();
    // Where the middle passes the glass's axis, in frames.
    let passes: Vec<f64> = (1..x.len())
        .filter(|&i| (x[i - 1] < 0.0) != (x[i] < 0.0))
        .map(|i| i as f64 + x[i] / (x[i - 1] - x[i]))
        .collect();
    let halves = (passes.len() - 1) as f64;
    let seconds = (passes[passes.len() - 1] - passes[0]) * f64::from(FRAME);
    let pace = 0.5 * halves / seconds;
    // The first mode's: the first zero of J1' over the radius.
    let k = 1.8412 / GLASS.radius;
    let pull = 9.81 * k + 0.0728 / 998.0 * k.powi(3);
    let expected = f64::from((pull * (k * level).tanh()).sqrt() / TAU);

    assert!(
        (pace / expected - 1.0).abs() < 0.05,
        "the water sloshes at {pace} Hz, {expected} by its depth"
    );
    drop(liquid);
    drop(renderer);
    assert_clean();
}
