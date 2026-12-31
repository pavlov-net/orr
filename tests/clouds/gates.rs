//! The clouds' code is compiled for the scenes that hold clouds and no others.

use std::any::Any;

use orr_atmosphere::presets::solar_disc;
use orr_atmosphere::{AtmosphereState, ClearAir, CloudState, Clouds};
use orr_lighting::path_may::{MAY_MEDIUM, MAY_VIEW};
use orr_lighting::{GuideKind, LightingDebugView, ViewLighting};
use orr_math::{Mat3, Vec3};
use orr_scene::path_may3::MAY3_MEDIUM_LAYER;
use orr_scene::testing::assert_clean;
use orr_scene::{Light, RendererDesc};
use tests::clouds::linked::KERNELS;
use tests::clouds::{dir, earth};
use tests::gpu::at_first_use;
use tests::lighting::bed::{
    Bed, Gate, Item, Paths, Spec, WHITE_FLOOR, assert_gate, line_up, render_paths,
};
use tests::lighting::device;

/// The clouds' layer in a pipeline's mask, whose third word is `path_may3`.
const LAYER: u128 = (MAY3_MEDIUM_LAYER as u128) << 64;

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
    let mut sky = AtmosphereState::new(&at_first_use(device()), &atmosphere, 0).unwrap();
    let clouds = Clouds {
        cover: 1.5,
        ..Clouds::default()
    };
    let mut state = cloudy.then(|| CloudState::new(&at_first_use(device()), &clouds).unwrap());
    let clear = ClearAir::new(device(), &sky).unwrap();
    let mut bed = Bed::with_linked(spec, &renderer, 200_000.0, |w| {
        if let Some(state) = &state {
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
        if let Some(state) = &mut state {
            sky.record_with_clouds(cx, &[], state).unwrap();
        } else {
            sky.record(cx, &[]).unwrap();
        }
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

/// A guide debug view resolves the same cloud depths as reconstruction. The upper half
/// looks above the floor, so only clouds can put anything in front of the sky.
#[test]
fn guide_view_holds_the_clouds_over_the_sky() {
    let depths = |mut bed: Bed, debug_view| {
        let mut paths = Paths::new(
            &KERNELS,
            ViewLighting {
                debug_view,
                ..ViewLighting::default()
            },
        );
        let _kept = exposed(&mut bed, &mut paths);
        render_paths(&mut bed, &paths, 1, 1);
        let mut depth = bed.guides().depth;
        depth.truncate(depth.len() / 2);
        depth
    };
    let mut beds = [bed(true), bed(true)];
    line_up(&mut beds);
    let [normal, guide] = beds;
    let actual = depths(normal, LightingDebugView::None);
    let debug = depths(guide, LightingDebugView::Guide(GuideKind::DiffuseAlbedo));
    assert!(actual.iter().any(|d| d[0] > 0.0));
    assert!(actual == debug);
    assert_clean();
}
