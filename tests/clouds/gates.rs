//! The clouds' code is compiled for the scenes that hold clouds and no others.

use std::any::Any;

use orr_atmosphere::AtmosphereState;
use orr_atmosphere::presets::solar_disc;
use orr_clouds::{ClearAir, CloudState, Clouds};
use orr_lighting::ViewLighting;
use orr_lighting::path_may::{MAY_MEDIUM, MAY_VIEW, MAY3_MEDIUM_LAYER};
use orr_math::{Mat3, Vec3};
use orr_scene::testing::assert_clean;
use orr_scene::{Light, RendererDesc};
use tests::clouds::linked::KERNELS;
use tests::clouds::{dir, earth};
use tests::lighting::bed::{Bed, Gate, Item, Paths, Spec, WHITE_FLOOR, assert_gate, render_paths};
use tests::lighting::device;

/// The clouds' layer in a pipeline's mask, whose highest word is `path_may3`.
const LAYER: u128 = (MAY3_MEDIUM_LAYER as u128) << 96;

/// A white floor under the sun and broken clouds, or under clear air of the same kernels.
fn bed(cloudy: bool) -> Bed {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let spec = Spec {
        copies: vec![Item {
            model: WHITE_FLOOR,
            linear: Mat3::IDENTITY,
            at: Vec3::ZERO,
        }],
        lights: vec![Light::Directional(solar_disc(dir(40.0, 30.0).as_vec3()))],
        environment: None,
        eye,
        target: eye + Vec3::new(0.0, 0.2, -1.0),
        fov_y: 1.0,
        focus: Some((eye, 1000.0)),
    };
    let renderer = RendererDesc {
        kernels: &KERNELS,
        ..RendererDesc::default()
    };
    let atmosphere = earth();
    let mut sky = AtmosphereState::new(device(), &atmosphere, 0).unwrap();
    let clouds = Clouds {
        cover: 1.5,
        ..Clouds::default()
    };
    let mut state = CloudState::new(device(), &sky, &clouds).unwrap();
    let clear = ClearAir::new(device(), &sky).unwrap();
    let mut bed = Bed::with_linked(spec, &renderer, 200_000.0, |w| {
        if cloudy {
            w.set_medium(state.data());
            w.set_environment(state.data());
        } else {
            w.set_medium(clear.data());
            w.set_environment(clear.data());
        }
    });
    sky.set_lights(&[bed.light_id(0)]);
    bed.set_scene_compute(Box::new(move |cx| {
        let _kept = &clear;
        sky.skip_fades();
        sky.record(cx, &[]).unwrap();
        state.record(cx, &atmosphere).unwrap();
    }));
    bed
}

/// Keeps a sunlit scene under the radiance target's ceiling.
fn exposed(bed: &mut Bed, _: &mut Paths) -> Box<dyn Any> {
    bed.set_pre_exposure(1.0 / 256.0);
    Box::new(())
}

/// A scene with clouds renders the same through the pipelines made for it as through those that may
/// meet everything, which it could not with the layer's bit clear.
#[test]
fn specialized_pipelines_hold_the_clouds() {
    let cloudy = || bed(true);
    assert_gate(
        &KERNELS,
        &Gate {
            what: "a floor under clouds",
            held: &[u128::from(MAY_VIEW | MAY_MEDIUM) | LAYER],
            ruled_out: 0,
            bed: &cloudy,
            setup: &exposed,
            settings: ViewLighting::default(),
        },
    );
    assert_clean();
}

/// Clear air in the kernels that link the clouds runs pipelines without them.
#[test]
fn clear_air_leaves_the_clouds_out() {
    let mut bed = bed(false);
    let mut paths = Paths::new(&KERNELS, ViewLighting::default());
    paths.specialize = true;
    let _kept = exposed(&mut bed, &mut paths);
    render_paths(&mut bed, &paths, 1, 1);
    let ran = bed.view().paths_ran().expect("the paths ran");
    assert!(!ran.ran.is_empty());
    for may in &ran.ran {
        assert_eq!(may & LAYER, 0, "{may:#x}");
    }
    assert_clean();
}
