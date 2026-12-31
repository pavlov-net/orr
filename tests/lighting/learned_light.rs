//! Learned light: views that leave most pixels' light past their first surface to a network that
//! learns it from the rest, against the reference, and through a fall of the light.

use std::f32::consts::FRAC_PI_2;

use orr_gpu::KernelSet;
use orr_lighting::ViewLighting;
use orr_math::{DVec3, Mat3, Vec3};
use orr_scene::{DirectionalLight, Light};
use tests::lighting::assert_clean;
use tests::lighting::bed::{
    Analytic, BRUSHED_FLOOR, Bed, CORNELL, Converges, EMITTER, FLOOR, GLOSSY_FLOOR, LAYERED_SPHERE,
    Paths, ROUGH_SLAB, SKY, SUN, Spec, WHITE_FLOOR, WIDE_SLAB, assert_blocks_agree, assert_close,
    image_mean, item_at, reference, render_paths,
};

fn learned() -> ViewLighting {
    ViewLighting {
        learned_light: true,
        ..ViewLighting::default()
    }
}

fn paths(settings: ViewLighting) -> Paths {
    Paths::new(&KernelSet::default(), settings)
}

/// How far learned light's frames may lie from the reference's.
const LEARNED: Converges = Converges {
    image: 0.03,
    block: 0.2,
    floor: 0.1,
};

/// What the scenes here share.
const EMPTY: Spec = Spec {
    copies: Vec::new(),
    lights: Vec::new(),
    environment: None,
    eye: Vec3::new(0.0, 0.5, 4.0),
    target: Vec3::new(0.0, 0.2, 0.0),
    fov_y: 0.8,
    focus: None,
};

/// Asserts learned light gives `spec` the light the reference finds, but in dark blocks.
fn assert_learns(what: &str, spec: Spec) {
    let mut bed = Bed::with(spec);
    bed.set_pre_exposure(1.0 / 64.0);
    let truth = render_paths(&mut bed, &paths(reference(12)), 1024, 0);
    // Only some 800 paths a frame teach the network, and past a cut the view shows whole paths.
    let learned = paths(learned());
    render_paths(&mut bed, &learned, 1024, 1);
    let got = bed.accumulate_on(1024, 512, 1, &mut |list, f| learned.record(list, f));
    assert_blocks_agree(what, &got, &truth, LEARNED);
}

/// What the network gives is the light whole paths find: in a closed room, on a brushed metal and
/// a rough floor seen at grazing angles, which mirror a sunlit panel in a dark sky, and under rough
/// glass with a lamp right above it, whose light the surfaces' first rays bring through the glass.
#[test]
fn learned_light_converges_to_the_reference() {
    let grazing = Spec {
        copies: vec![
            item_at(BRUSHED_FLOOR, Mat3::IDENTITY, Vec3::new(-5.0, 0.0, 0.0)),
            item_at(FLOOR, Mat3::IDENTITY, Vec3::new(5.0, 0.0, 0.0)),
            item_at(
                WHITE_FLOOR,
                Mat3::from_rotation_x(FRAC_PI_2) * Mat3::from_diagonal(Vec3::splat(0.1)),
                Vec3::new(0.0, 0.7, -2.0),
            ),
        ],
        // It shines along the floor onto the panel.
        lights: vec![Light::Directional(DirectionalLight {
            direction_to_light: Vec3::new(0.0, 0.02, 1.0).normalize(),
            ..SUN
        })],
        environment: Some(SKY.map(|c| 0.05 * c)),
        ..EMPTY
    };
    let glass = Spec {
        copies: vec![
            item_at(FLOOR, Mat3::IDENTITY, Vec3::ZERO),
            item_at(ROUGH_SLAB, Mat3::IDENTITY, Vec3::new(0.0, 0.8, 0.0)),
            // Wide, for rays to find it often.
            item_at(
                EMITTER,
                Mat3::from_diagonal(Vec3::new(3.0, 1.0, 3.0)),
                Vec3::new(0.0, 1.2, 0.0),
            ),
        ],
        ..EMPTY
    };
    assert_learns("a closed room", Analytic::CornellBox.spec());
    assert_learns("rough floors at grazing angles", grazing);
    assert_learns("a floor under rough glass", glass);
    assert_clean();
}

/// Polished surfaces, whose reflections their own rays bring, show a wall that takes all its light
/// through clear glass as bright as whole paths do.
#[test]
fn learned_light_leaves_reflections_the_light_through_glass() {
    let polish = Spec {
        copies: vec![
            item_at(GLOSSY_FLOOR, Mat3::IDENTITY, Vec3::ZERO),
            item_at(
                LAYERED_SPHERE,
                Mat3::from_diagonal(Vec3::splat(0.4)),
                Vec3::new(1.0, 0.4, 0.0),
            ),
            item_at(
                WHITE_FLOOR,
                Mat3::from_rotation_x(FRAC_PI_2) * Mat3::from_diagonal(Vec3::splat(0.4)),
                Vec3::new(0.0, 0.0, -2.0),
            ),
            item_at(WIDE_SLAB, Mat3::IDENTITY, Vec3::new(0.0, 3.0, 0.0)),
        ],
        lights: vec![Light::Directional(DirectionalLight {
            direction_to_light: Vec3::new(0.0, 1.0, 1.0).normalize(),
            ..SUN
        })],
        ..EMPTY
    };
    assert_learns("polished surfaces under clear glass", polish);
    assert_clean();
}

/// Learned light shows what whole paths find also where the view turns to a room from an empty sky,
/// which taught the network nothing, and soon after a sun goes out, or a lamp that was turned up
/// shortly before is dimmed, whose light would otherwise linger in what the network learned.
#[test]
fn learned_light_follows_the_view_and_the_lights() {
    let lamp = |intensity: f32| Light::Point {
        position: DVec3::new(0.0, 1.5, 0.3),
        intensity: Vec3::splat(intensity),
        shaping: None,
        shadows: true,
    };
    let sun = Light::Directional(DirectionalLight {
        direction_to_light: Vec3::new(0.0, 0.3, 1.0).normalize(),
        ..SUN
    });
    let room = Spec {
        copies: vec![item_at(CORNELL, Mat3::IDENTITY, Vec3::ZERO)],
        lights: vec![lamp(50.0)],
        ..Analytic::CornellBox.spec()
    };
    let mut bed = Bed::with(room.clone());
    bed.set_pre_exposure(1.0 / 64.0);
    let truth = image_mean(&render_paths(&mut bed, &paths(reference(12)), 256, 0));
    bed.spec.target = 2.0 * room.eye - room.target;
    let learned = paths(learned());
    render_paths(&mut bed, &learned, 80, 1);
    // The frames so far, of a view that no cut starts anew.
    let mut first = 80;
    let mut render = |bed: &mut Bed, frames| {
        let got = bed.accumulate_on(first, frames, 1, &mut |list, f| learned.record(list, f));
        first += frames;
        image_mean(&got)
    };
    bed.spec.target = room.target;
    render(&mut bed, 1);
    assert_close("a room turned to", render(&mut bed, 32), truth, 0.15);
    render(&mut bed, 48);
    bed.set_light(1, Some(sun));
    render(&mut bed, 64);
    bed.set_light(1, None);
    render(&mut bed, 32);
    assert_close("after a sun goes out", render(&mut bed, 32), truth, 0.15);
    bed.set_light(0, Some(lamp(1000.0)));
    render(&mut bed, 40);
    bed.set_light(0, Some(lamp(50.0)));
    render(&mut bed, 4);
    assert_close("a room just dimmed", render(&mut bed, 8), truth, 0.3);
    render(&mut bed, 36);
    assert_close("a dimmed room", render(&mut bed, 32), truth, 0.15);
    assert_clean();
}
