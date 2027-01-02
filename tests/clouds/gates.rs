//! The clouds' code is compiled for the scenes that hold clouds and no others.

use std::any::Any;

use orr_atmosphere::presets::solar_disc;
use orr_atmosphere::{Atmosphere, AtmosphereState, ClearAir, CloudState, Clouds};
use orr_lighting::path_may::{MAY_MEDIUM, MAY_VIEW};
use orr_lighting::{GuideKind, LightingDebugView, ReferenceSettings, ViewLighting};
use orr_math::{Mat3, Vec3};
use orr_scene::path_may3::MAY3_MEDIUM_LAYER;
use orr_scene::{Light, RendererDesc};
use tests::clouds::linked::KERNELS;
use tests::clouds::{airless, dir, earth};
use tests::gpu::assert_clean;
use tests::gpu::at_first_use;
use tests::lighting::bed::{
    Bed, Gate, Item, MIRROR, Paths, Spec, WHITE_FLOOR, assert_gate, image_mean, line_up,
    render_paths,
};
use tests::lighting::device;

/// The clouds' layer in a pipeline's mask, whose third word is `path_may3`.
const LAYER: u128 = (MAY3_MEDIUM_LAYER as u128) << 64;

/// A white floor under the sun and broken clouds, or under clear air of the same kernels.
fn bed(cloudy: bool) -> Bed {
    let clouds = Clouds {
        cover: 1.5,
        ..Clouds::default()
    };
    facing(
        cloudy.then_some(clouds),
        2.0,
        Vec3::new(0.0, 0.2, -1.0),
        1.0,
    )
}

fn to_sun() -> Vec3 {
    dir(40.0, 30.0).as_vec3()
}

/// The same with the floor at a fixed angular size from `height` m above it.
fn facing(clouds: Option<Clouds>, height: f32, forward: Vec3, fov_y: f32) -> Bed {
    let eye = Vec3::Y * height;
    let spec = Spec {
        copies: vec![Item {
            model: WHITE_FLOOR,
            linear: Mat3::from_diagonal(Vec3::splat(height / 2.0)),
            at: Vec3::ZERO,
        }],
        lights: vec![Light::Directional(solar_disc(to_sun()))],
        environment: None,
        eye,
        target: eye + forward,
        fov_y,
        focus: Some((eye, 1000.0)),
    };
    under_sky(spec, &earth(), clouds, false)
}

fn under_sky(
    spec: Spec,
    atmosphere: &Atmosphere,
    clouds: Option<Clouds>,
    trace_ground: bool,
) -> Bed {
    let renderer = RendererDesc {
        kernels: &KERNELS,
        ..RendererDesc::default()
    };
    let mut sky = AtmosphereState::new(&at_first_use(device()), atmosphere, 0).unwrap();
    sky.set_trace_ground(trace_ground);
    let mut state = clouds.map(|c| CloudState::new(&at_first_use(device()), &c).unwrap());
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

/// In optically thin air the reflected sky barely changes with the camera's height.
/// Restarting the reflected ray at the camera loses the column below it.
#[test]
fn reference_sky_starts_at_the_mirror() {
    let settings = ViewLighting {
        reference: Some(ReferenceSettings::default()),
        ..ViewLighting::default()
    };
    let reflected = |height: f32| {
        let eye = Vec3::Y * height;
        let spec = Spec {
            copies: vec![Item {
                model: MIRROR,
                linear: Mat3::from_rotation_x(-std::f32::consts::FRAC_PI_2) * height,
                at: Vec3::ZERO,
            }],
            lights: vec![Light::Directional(solar_disc(to_sun()))],
            environment: None,
            eye,
            target: eye + Vec3::new(0.0, -1.0, -0.1),
            fov_y: 0.1,
            focus: Some((eye, 1000.0)),
        };
        let mut bed = under_sky(spec, &airless(), None, false);
        let paths = Paths::new(&KERNELS, settings);
        image_mean(&render_paths(&mut bed, &paths, 4, 1))[1]
    };
    let near = reflected(10.0);
    let high = reflected(32_000.0);
    assert!((high / near - 1.0).abs() < 0.05, "{high} vs {near}");
    assert_clean();
}

/// Most of the air above the eye lies beyond the near range. It sees the white floor
/// only when a scattered ray can come back to the scene from there.
#[test]
fn the_reference_sky_sees_the_ground_mesh() {
    let mut air = earth();
    air.ground_albedo = Vec3::ZERO;
    air.aerosol.optical_depth_550 = 0.0;
    let eye = 20.0 * Vec3::Y;
    let zenith = |trace_ground| {
        let spec = Spec {
            copies: vec![Item {
                model: WHITE_FLOOR,
                linear: Mat3::from_diagonal(Vec3::splat(10_000.0)),
                at: Vec3::ZERO,
            }],
            lights: vec![Light::Directional(solar_disc(to_sun()))],
            environment: None,
            eye,
            target: eye + Vec3::new(0.0, 1.0, -0.1),
            fov_y: 0.2,
            focus: Some((eye, 1000.0)),
        };
        let mut bed = under_sky(spec, &air, None, trace_ground);
        bed.set_pre_exposure(1.0 / 256.0);
        let mut paths = Paths::new(
            &KERNELS,
            ViewLighting {
                reference: Some(ReferenceSettings::default()),
                ..ViewLighting::default()
            },
        );
        paths.specialize = true;
        image_mean(&render_paths(&mut bed, &paths, 8, 1))[1]
    };
    let dark = zenith(false);
    let lit = zenith(true);
    assert!(dark > 0.0 && lit > 1.2 * dark, "{lit} vs {dark}");
    assert_clean();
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

/// Reconstruction must not see a surface normal or roughness through opaque cloud.
#[test]
fn clouds_hide_the_floor_from_reconstruction() {
    let guides = |clouds| {
        let mut bed = facing(clouds, 14_000.0, Vec3::new(0.0, -1.0, -0.2), 0.4);
        let mut paths = Paths::new(&KERNELS, ViewLighting::default());
        let _kept = exposed(&mut bed, &mut paths);
        render_paths(&mut bed, &paths, 1, 1);
        bed.guides()
    };
    let floor = guides(None);
    let overcast = guides(Some(Clouds {
        cover: 30.0,
        ice: -1.0,
        ..Clouds::default()
    }));
    for i in 0..floor.depth.len() {
        assert!(floor.normal_roughness[i][1] > 0.99);
        assert!(overcast.depth[i][0] > floor.depth[i][0]);
        assert_eq!(overcast.normal_roughness[i], [0.0; 4]);
    }
    assert_clean();
}

/// The sun's disc behind thin cloud is as bright in real time as in the reference: the cloud dims it
/// once, in both.
#[test]
fn the_sun_shines_through_thin_cloud_as_in_the_reference() {
    let veil = Clouds {
        cover: -30.0,
        ice: 1.0,
        ..Clouds::default()
    };
    let disc = |clouds, reference: bool| {
        // Inside the disc.
        let mut bed = facing(clouds, 2.0, to_sun(), 0.004);
        bed.set_pre_exposure(1e-6);
        let settings = ViewLighting {
            reference: reference.then(ReferenceSettings::default),
            ..ViewLighting::default()
        };
        let paths = Paths::new(&KERNELS, settings);
        image_mean(&render_paths(&mut bed, &paths, 32, 1))[1]
    };
    // Each over its own clear sun, which the modes' air dims a little differently.
    let [seen, traced] = [false, true].map(|r| disc(Some(veil), r) / disc(None, r));
    assert!(
        (0.05..0.9).contains(&traced) && (seen / traced - 1.0).abs() < 0.05,
        "the cloud leaves {seen:.4} of the sun in real time and {traced:.4} in the reference"
    );
    assert_clean();
}
