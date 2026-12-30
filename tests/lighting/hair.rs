//! Strands that scatter light as hair: a furnace, a strand seen in a mirror against the same strand
//! seen straight on, a strand half in shadow against the same strand in the sun, and fine hair in its
//! neighbor's shadow.

use orr_gpu::KernelSet;
use orr_lighting::{LightReuse, ViewLighting};
use orr_math::{Mat3, Vec3};
use orr_pack::material::Hair;
use orr_scene::{DirectionalLight, DiscProfile, Light};
use tests::lighting::bed::{
    Analytic, Bed, FLOOR, FURNACE_RADIANCE, Item, MIRROR, Paths, Spec, StrandRow, assert_close,
    mean_where, pixel_of, reference, render_paths, surface_mean,
};
use tests::lighting::{assert_clean, device, require};

fn paths(settings: ViewLighting) -> Paths {
    Paths::new(&KernelSet::default(), settings)
}

/// Strands that absorb nothing return the light of a uniform environment, whichever way a path
/// is lit: all of them in the reference, in real time and with its light samples reused.
#[test]
fn hair_that_absorbs_nothing_returns_a_uniform_environment() {
    let mut bed = Bed::with(Spec {
        copies: Vec::new(),
        lights: Vec::new(),
        environment: Some(FURNACE_RADIANCE),
        eye: Vec3::new(0.3, 0.2, 3.0),
        target: Vec3::ZERO,
        fov_y: 0.6,
        focus: None,
    });
    // Far enough apart that few paths go on between them.
    bed.set_hair(
        StrandRow {
            count: 3,
            first: Vec3::new(-0.6, -0.8, 0.0),
            step: Vec3::new(0.5, 0.0, 0.0),
            along: Vec3::new(0.2, 1.6, 0.3),
            radius: 0.08,
            albedo: [0.5; 3],
        },
        Hair {
            tilt: 0.05,
            ..Hair::default()
        },
    );
    let expected = FURNACE_RADIANCE.map(f64::from);
    for (what, settings) in [
        ("the reference", reference(8)),
        ("real time", ViewLighting::default()),
        (
            "real time with light reuse",
            ViewLighting {
                light_reuse: Some(LightReuse::default()),
                ..ViewLighting::default()
            },
        ),
    ] {
        let image = render_paths(&mut bed, &paths(settings), 64, 1);
        assert_close(what, surface_mean(&image), expected, 0.005);
        let sky = mean_where(&image, |p| p[3] < 0.5);
        assert_close(&format!("the sky in {what}"), sky, expected, 1e-3);
    }
    assert_clean();
}

/// Close strands that absorb nothing still return the light of a uniform environment in real time,
/// though much of it scatters off more of them than a path has bounces elsewhere.
#[test]
fn close_hair_keeps_light_that_scatters_often() {
    let mut bed = Bed::with(Spec {
        copies: Vec::new(),
        eye: Vec3::new(0.0, 0.0, 3.0),
        ..Analytic::Furnace.spec()
    });
    // One behind the other as the eye sees them, so light goes on between them.
    bed.set_hair(
        StrandRow {
            count: 24,
            first: Vec3::new(-0.6, -0.8, 0.5),
            step: Vec3::new(0.05, 0.0, -0.05),
            along: Vec3::new(0.0, 1.6, 0.0),
            radius: 0.03,
            albedo: [0.5; 3],
        },
        Hair::default(),
    );
    let settings = ViewLighting {
        max_bounces: 0,
        ..ViewLighting::default()
    };
    let image = render_paths(&mut bed, &paths(settings), 64, 1);
    assert_close(
        "close strands",
        surface_mean(&image),
        FURNACE_RADIANCE.map(f64::from),
        0.005,
    );
    assert_clean();
}

/// A mirror shows a strand of hair as the eye would see it from the mirror's other side: a path's
/// first vertex, which the G-buffer keeps, scatters as its second, which a ray meets. Each lobe
/// leaves the strand by an angle of its own, so a strand turned around or by an angle differs.
#[test]
fn a_mirror_shows_hair_as_the_eye_sees_it() {
    // The mirror stands at this z between the strand and the far eye, facing the strand.
    const MIRROR_Z: f32 = 2.0;
    let sun = Light::Directional(DirectionalLight {
        direction_to_light: Vec3::new(-0.6, 0.5, 0.6).normalize(),
        illuminance: Vec3::splat(1000.0),
        angular_radius: 0.02,
        disc: DiscProfile::Uniform,
    });
    let seen = |far: bool| Spec {
        copies: if far {
            Vec::new()
        } else {
            vec![Item {
                model: MIRROR,
                linear: Mat3::from_rotation_y(std::f32::consts::PI),
                at: Vec3::new(1.5, 0.0, MIRROR_Z),
            }]
        },
        lights: vec![sun],
        environment: None,
        eye: Vec3::new(3.0, 0.0, if far { 2.0 * MIRROR_Z } else { 0.0 }),
        target: Vec3::new(0.0, 0.0, if far { 0.0 } else { 2.0 * MIRROR_Z }),
        fov_y: 0.3,
        focus: None,
    };
    let along = Vec3::new(0.3, 1.2, 0.2);
    let radius = 0.25;
    let image = |far: bool| {
        let mut bed = Bed::with(seen(far));
        bed.set_hair(
            StrandRow {
                count: 1,
                first: -0.5 * along,
                step: Vec3::ZERO,
                along,
                radius,
                albedo: [0.7, 0.4, 0.2],
            },
            Hair {
                tilt: 0.1,
                absorption: 0.3,
                roughness_r: [0.02, 0.2],
                roughness_tt: [0.01, 0.1],
                roughness_trt: [0.05, 0.3],
                ..Hair::default()
            },
        );
        let bounces = if far { 0 } else { 1 };
        render_paths(&mut bed, &paths(reference(bounces)), 64, 1)
    };
    let [straight, mirrored] = [true, false].map(image);
    // Across the strand and up it, on the side of it that the eye sees.
    let to_eye = Vec3::new(3.0, 0.0, 2.0 * MIRROR_Z).normalize();
    let across = to_eye.cross(along).normalize();
    for x in [-0.7, -0.35, 0.0, 0.35, 0.7f32] {
        for y in [-0.3, 0.3] {
            let p = y * along + radius * (x * across + (1.0 - x * x).sqrt() * to_eye);
            let beyond = Vec3::new(p.x, p.y, 2.0 * MIRROR_Z - p.z);
            let a = straight.around(pixel_of(&seen(true), p), 2);
            let b = mirrored.around(pixel_of(&seen(false), beyond), 2);
            assert!(a[0] > 0.0, "nothing lights the strand at {x}, {y}");
            assert_close(&format!("the strand at {x}, {y}"), b, a, 0.05);
        }
    }
    assert_clean();
}

/// A shadow's edge along a strand shows where light leaves it: where it arrives for light off the
/// strand, and across it for light through it.
#[test]
fn a_shadow_covers_the_part_of_a_strand_it_falls_on() {
    let radius = 0.25;
    // Two points of the strand that the eye sees, in radii across it: (-0.6, 0.8) and (0.6, 0.8).
    let points = [-0.6, 0.6f32];
    // The light comes from (0.6, 0.8) and (0.6, -0.8) across the strand. Through the strand it
    // leaves at (0.6, -0.8) and (0.936, 0.352). The edge falls between the points.
    for (what, z, edge) in [("off", 0.64, 0.0), ("through", -0.64, 0.77)] {
        let to_light = Vec3::new(0.48, 0.6, z);
        let seen = |shaded: bool| Spec {
            // 1 m above the points, facing down, to the right of the edge.
            copies: if shaded {
                let left = radius * edge + to_light.x / to_light.y;
                vec![Item {
                    model: FLOOR,
                    linear: Mat3::from_rotation_x(std::f32::consts::PI),
                    at: Vec3::new(left + 5.0, 1.0, 0.0),
                }]
            } else {
                Vec::new()
            },
            lights: vec![Light::Directional(DirectionalLight {
                direction_to_light: to_light,
                illuminance: Vec3::splat(1000.0),
                angular_radius: 0.005,
                disc: DiscProfile::Uniform,
            })],
            environment: None,
            eye: Vec3::new(0.0, 0.0, 4.0),
            target: Vec3::ZERO,
            fov_y: 0.3,
            focus: None,
        };
        let [open, shaded] = [false, true].map(|shaded| {
            let mut bed = Bed::with(seen(shaded));
            bed.set_hair(
                StrandRow {
                    count: 1,
                    first: Vec3::new(0.0, -0.5, 0.0),
                    step: Vec3::ZERO,
                    along: Vec3::Y,
                    radius,
                    albedo: [0.5; 3],
                },
                Hair::default(),
            );
            let image = render_paths(&mut bed, &paths(reference(0)), 64, 1);
            points.map(|x| {
                let on = radius * Vec3::new(x, 0.0, (1.0 - x * x).sqrt());
                image.around(pixel_of(&seen(false), on), 2)
            })
        });
        let [lit, dark] = shaded;
        assert!(open[1][0] > 0.0, "no light {what} the strand");
        assert_eq!(dark, [0.0; 3], "light {what} the strand's shaded part");
        assert_close(&format!("light {what} its other part"), lit, open[0], 0.02);
    }
    assert_clean();
}

/// Away from the origin, light still leaves hair as fine as a person's close enough to meet the
/// next strand, a radius away.
#[test]
fn fine_hair_shades_its_neighbor_away_from_the_origin() {
    if !require(device().caps().lss, "no linear swept spheres") {
        return;
    }
    let radius = 5e-5;
    let at = Vec3::new(5.0, 0.0, 0.0);
    // The first strand stands in the second one's shadow.
    let centers = [-1.5, 1.5].map(|x| at + Vec3::new(x * radius, 0.0, 0.0));
    let seen = Spec {
        copies: Vec::new(),
        lights: vec![Light::Directional(DirectionalLight {
            direction_to_light: Vec3::X,
            illuminance: Vec3::splat(1000.0),
            angular_radius: 0.005,
            disc: DiscProfile::Uniform,
        })],
        environment: None,
        eye: at + Vec3::new(0.0, 0.0, 0.2),
        target: at,
        fov_y: 0.003,
        focus: None,
    };
    // On the light's side of each strand, where the eye sees it.
    let pixels = centers.map(|c| pixel_of(&seen, c + radius * Vec3::new(0.7, 0.0, 0.714)));
    let mut bed = Bed::with(seen);
    bed.set_hair(
        StrandRow {
            count: 2,
            first: centers[0] - 0.01 * Vec3::Y,
            step: centers[1] - centers[0],
            along: 0.02 * Vec3::Y,
            radius,
            albedo: [0.5; 3],
        },
        Hair::default(),
    );
    let image = render_paths(&mut bed, &paths(reference(0)), 64, 1);
    let [shaded, lit] = pixels.map(|p| image.around(p, 1));
    assert!(lit[0] > 0.0, "no light on the second strand");
    assert_eq!(shaded, [0.0; 3], "light on the first strand");
    assert_clean();
}
