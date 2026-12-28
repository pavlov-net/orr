#![allow(clippy::print_stderr)]

//! `AtmosphereMedium` against the f64 reference on the same segments: closed-form transmittance, a
//! mirror's long reflection segments, views of the ground and past the limb from space, and the
//! step at the horizon between a distant surface and the sky just above it.

use orr_atmosphere::Atmosphere;
use orr_atmosphere::reference::{Channels, Light, Precision, Reference};
use orr_atmosphere::spectrum::SOLAR_ILLUMINANCE;
use orr_color::luminance;
use orr_math::DVec3;
use orr_scene::testing::assert_clean;
use tests::atmosphere::{Probe, Rig, dir, earth, foggy, probe, sky_radiance, solar_rec2020};

const EYE: DVec3 = DVec3::new(0.0, 2.0, 0.0);
/// `SceneRoot::near_range` by default.
const NEAR_RANGE: f64 = 256.0;

const SINGLE: Precision = Precision {
    relative_error: 0.005,
    max_samples: 0,
};

/// A segment: its origin, length and direction.
type Segment = (DVec3, f64, DVec3);

/// The pairs the probes read: origin and `t`, direction.
fn input(rig: &Rig, segments: &[Segment]) -> Vec<[f32; 4]> {
    segments
        .iter()
        .flat_map(|&(o, t, d)| {
            let [x, y, z, _] = rig.render(o);
            [
                [x, y, z, t as f32],
                [d.x as f32, d.y as f32, d.z as f32, 0.0],
            ]
        })
        .collect()
}

fn rgb(c: [f32; 4]) -> [f64; 3] {
    [c[0], c[1], c[2]].map(f64::from)
}

/// `AtmosphereMedium.transmittance` over each segment.
fn transmittance(rig: &Rig, segments: &[Segment]) -> Vec<[f64; 3]> {
    let n = segments.len() as u32;
    probe(
        rig.block(),
        "medium_transmittance_along",
        n.into(),
        Probe {
            threads: n,
            count: n,
            input: &input(rig, segments),
            ..Probe::default()
        },
    )
    .into_iter()
    .map(rgb)
    .collect()
}

/// Lighting's `segment_steps` by default.
const STEPS: u32 = 16;

/// `segment_inscatter` over each segment in `steps` steps: its in-scatter, nits under
/// `solar_disc`, and transmittance.
fn segments(rig: &Rig, segments: &[Segment], steps: u32) -> Vec<([f64; 3], [f64; 3])> {
    let n = segments.len() as u32;
    let lighting = rig.lighting.as_ref().expect("a rig with lighting");
    let out = probe(
        rig.block(),
        "medium_segment",
        2 * u64::from(n),
        Probe {
            threads: n,
            count: n,
            input: &input(rig, segments),
            layer: steps,
            set: lighting.light_set().address().0,
            ..Probe::default()
        },
    );
    out.chunks(2).map(|c| (rgb(c[0]), rgb(c[1]))).collect()
}

/// The worst channel's relative difference.
fn worst(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3)
        .map(|c| (a[c] - b[c]).abs() / b[c].abs().max(1e-30))
        .fold(0.0, f64::max)
}

/// Lowest altitudes of rays past the limb, m.
const TANGENTS: [f64; 5] = [500.0, 5_000.0, 20_000.0, 50_000.0, 110_000.0];

/// The direction from the eye `altitude` above the origin whose ray is lowest at `tangent`.
fn past(atmosphere: &Atmosphere, altitude: f64, tangent: f64) -> DVec3 {
    let radius = f64::from(atmosphere.planet_radius);
    let s = (radius + tangent) / (radius + altitude);
    DVec3::new(s, -(1.0 - s * s).sqrt(), 0.0)
}

/// The distance along `d` from the eye `altitude` above the origin to the ground, or 1000 km where
/// the ray does not reach it.
fn to_ground(atmosphere: &Atmosphere, altitude: f64, d: DVec3) -> f64 {
    let radius = f64::from(atmosphere.planet_radius);
    let b = (radius + altitude) * d.y;
    let disc = b * b - altitude * (2.0 * radius + altitude);
    if b < 0.0 && disc >= 0.0 {
        -b - disc.sqrt()
    } else {
        1e6
    }
}

/// Segments up to 100 km, elevations 0 to 90 deg, start altitudes 0 to 5 km, with height fog:
/// and chords of the planet up to 3000 km long, down from space, up out of the air, and in and out
/// again past the limb: the closed form within 1% relative or 1e-4 absolute of the f64 integral of
/// the same bands.
#[test]
fn finite_transmittance_against_the_reference() {
    let atmosphere = foggy();
    let mut rig = Rig::new(&atmosphere);
    rig.frame(Some(dir(30.0, 0.0)), EYE);
    let reference = Reference::new(&atmosphere);
    let run = reference.run(Channels::Rgb);
    let radius = f64::from(atmosphere.planet_radius);
    let mut cases = Vec::new();
    for altitude in [0.0, 2.0, 300.0, 1_000.0, 5_000.0] {
        for elevation in [0.0, 0.1, 0.5, 2.0, 5.0, 20.0, 45.0, 90.0] {
            for t in [10.0, 100.0, 1_000.0, 5_000.0, 20_000.0, 50_000.0, 100_000.0] {
                cases.push((
                    DVec3::new(0.0, altitude, 0.0),
                    t,
                    dir(elevation, 37.0).normalize(),
                ));
            }
        }
    }
    for altitude in [0.0, 10_000.0, 25_000.0, 99_000.0, 400_000.0] {
        let eye = DVec3::Y * altitude;
        for tangent in TANGENTS.into_iter().filter(|&t| t < altitude) {
            let d = past(&atmosphere, altitude, tangent);
            // To just before, at and past the lowest point, and out of the air again.
            let lowest = -(radius + altitude) * d.y;
            for t in [0.5, 0.9, 1.0, 1.1, 1.5, 2.0].map(|f| f * lowest) {
                cases.push((eye, t, d));
                cases.push((eye + d * t, t, -d));
            }
        }
        for elevation in [-90.0, -60.0, -25.0, 0.0, 3.0] {
            let d = dir(elevation, 200.0);
            let to_ground = to_ground(&atmosphere, altitude, d);
            for t in [0.3, 0.7, 0.97, 1.0].map(|f| f * to_ground) {
                cases.push((eye, t, d));
            }
        }
    }
    let got = transmittance(&rig, &cases);
    for (&(o, t, d), g) in cases.iter().zip(&got) {
        // To the ground is not through it.
        let want = run.transmittance(o, d, t * (1.0 - 1e-9));
        for c in 0..3 {
            let error = (g[c] - want[c]).abs();
            assert!(
                error < 1e-4 || error < 0.01 * want[c],
                "at {} m, {t} m along {d}: channel {c} {} against {}",
                o.y,
                g[c],
                want[c]
            );
        }
    }
    assert_clean();
}

/// Toward a light: the transmittance LUT at the point's altitude; and transmittance stays
/// a number on segments far outside the atmosphere's layers (a medium with a zero coefficient,
/// eyes in space and points below the ground).
#[test]
fn transmittance_toward_lights_and_on_extreme_segments() {
    let atmosphere = foggy();
    let mut rig = Rig::new(&atmosphere);
    rig.frame(Some(dir(30.0, 0.0)), EYE);
    let reference = Reference::new(&atmosphere);
    let run = reference.run(Channels::Groups);

    // Fog stays in the reference's column table as in the LUT's closed form.
    let mut cases = Vec::new();
    for altitude in [2.0, 1_000.0, 5_000.0] {
        for elevation in [2.0, 10.0, 30.0, 90.0] {
            cases.push((
                DVec3::new(25_000.0, altitude, -9_000.0),
                f64::INFINITY,
                dir(elevation, 11.0),
            ));
        }
    }
    let got = transmittance(&rig, &cases);
    for (&(o, _, d), g) in cases.iter().zip(&got) {
        let values = run.transmittance(o, d, f64::INFINITY);
        let sunlight = run.rec2020(&values);
        let solar = *orr_atmosphere::spectrum::SOLAR_COLOR;
        let want = [0, 1, 2].map(|c| sunlight[c] / solar[c]);
        let error = worst(*g, want);
        assert!(
            error < 0.02,
            "at {} m toward {d}: {g:?} against {want:?}",
            o.y
        );
    }

    let down = DVec3::new(0.0, -1.0, 0.0);
    let extreme = [
        // Space to far under the ground.
        (DVec3::new(0.0, 400_000.0, 0.0), 500_000.0, down),
        (DVec3::new(0.0, 400_000.0, 0.0), 4_000_000.0, down),
        // Below the ground, level and upward.
        (DVec3::new(0.0, -3_000.0, 0.0), 20_000.0, dir(0.0, 0.0)),
        (DVec3::new(0.0, -3_000.0, 0.0), 20_000.0, dir(10.0, 0.0)),
        // So far below it that the fog's density overflows at both ends.
        (DVec3::new(0.0, -40_000.0, 0.0), 20_000.0, dir(10.0, 0.0)),
        // Below the ground and above the top, toward a light.
        (
            DVec3::new(0.0, -3_000.0, 0.0),
            f64::INFINITY,
            dir(10.0, 0.0),
        ),
        (
            DVec3::new(0.0, 400_000.0, 0.0),
            f64::INFINITY,
            dir(-10.0, 0.0),
        ),
    ];
    let got = transmittance(&rig, &extreme);
    for (case, g) in extreme.iter().zip(&got) {
        assert!(
            g.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)),
            "{case:?}: {g:?}"
        );
    }
    assert!(got[1].iter().all(|&c| c < 1e-6), "{:?}", got[1]);
    assert_clean();
}

/// From a mirror on the ground up to terrain 5 and 20 km away, rising at 0.5 to 5 deg, lights at
/// 5, 30 and 60 deg ahead of and behind it, height fog off and on: lighting's march through the
/// medium within 5% of the reference's segment, single scattering on both sides.
#[test]
fn reflection_segments_match_the_reference() {
    for atmosphere in [earth(), foggy()] {
        check_reflection_segments(&atmosphere);
    }
    assert_clean();
}

/// The ground seen from 20 and 400 km up, straight down, at a slant and near the horizon, and rays
/// from there past the limb and out of the air, under a high light, one 10 deg high and one 5 deg
/// below the horizon under the eye, height fog off and on: lighting's march within 5% of the
/// reference, single scattering on both sides, each channel against itself or, near zero, 5% of the
/// luminance. Past the terminator the lit air is a short stretch at the far end of the limb, which
/// takes the march twice the steps.
#[test]
fn views_from_space_match_the_reference() {
    let mut worst_of_all = 0.0f64;
    for atmosphere in [earth(), foggy()] {
        let fog = atmosphere.height_fog.is_some();
        let mut rig = Rig::with_lighting(&atmosphere);
        rig.sky.set_multiple_scattering(false);
        let reference = Reference::new(&atmosphere);
        let run = reference.run(Channels::Rgb);
        for altitude in [20_000.0, 400_000.0] {
            let eye = DVec3::Y * altitude;
            let mut cases = Vec::new();
            for d in [
                dir(-90.0, 0.0),
                dir(-50.0, 0.0),
                dir(-50.0, 180.0),
                past(&atmosphere, altitude, -20_000.0),
                past(&atmosphere, altitude, -2_000.0),
            ] {
                cases.push((eye, to_ground(&atmosphere, altitude, d), d));
            }
            for tangent in [2_000.0, 12_000.0, 40_000.0] {
                if tangent < altitude {
                    cases.push((eye, 5e6, past(&atmosphere, altitude, tangent)));
                }
            }
            for (light, azimuth, steps) in [
                (60.0, 30.0, STEPS),
                (10.0, 20.0, STEPS),
                (10.0, 160.0, STEPS),
                (-5.0, 20.0, 2 * STEPS),
            ] {
                let sun = dir(light, azimuth);
                rig.frame(Some(sun), eye);
                let got = segments(&rig, &cases, steps);
                for (&(o, t, d), (s, through)) in cases.iter().zip(&got) {
                    let want = run.segment(o, d, t, &Light::solar(sun), &SINGLE);
                    let want_s = run
                        .rec2020(&want.inscatter.values)
                        .map(|v| v * SOLAR_ILLUMINANCE);
                    let y = luminance(want_s);
                    let e = (0..3)
                        .map(|c| (s[c] - want_s[c]).abs() / want_s[c].max(0.05 * y))
                        .fold(0.0, f64::max);
                    let f = (0..3)
                        .map(|c| (through[c] - want.transmittance[c]).abs())
                        .fold(0.0, f64::max);
                    eprintln!(
                        "fog {fog:>5}, {altitude:>6} m, light {light:>3} az {azimuth:>3}, along \
                         ({:.4}, {:.4}): {y:.3e} cd/m^2, in-scatter off by {:.2}%, transmittance by {f:.4}",
                        d.x,
                        d.y,
                        e * 100.0
                    );
                    worst_of_all = worst_of_all.max(e).max(f);
                }
            }
        }
    }
    assert!(worst_of_all < 0.05, "off by {:.2}%", worst_of_all * 100.0);
    assert_clean();
}

fn check_reflection_segments(atmosphere: &Atmosphere) {
    let mut rig = Rig::with_lighting(atmosphere);
    rig.sky.set_multiple_scattering(false);
    let reference = Reference::new(atmosphere);
    let run = reference.run(Channels::Rgb);
    let mirror = DVec3::new(0.0, 0.0, -50.0);
    for (light, azimuth) in [
        (5.0, 20.0),
        (30.0, 20.0),
        (60.0, 20.0),
        (5.0, 150.0),
        (30.0, 150.0),
    ] {
        let sun = dir(light, azimuth);
        rig.frame(Some(sun), EYE);
        let mut cases = Vec::new();
        for t in [5_000.0, 20_000.0] {
            for elevation in [0.5, 2.0, 5.0] {
                cases.push((mirror, t, dir(elevation, 0.0)));
            }
        }
        for (&(o, t, d), (s, through)) in cases.iter().zip(&segments(&rig, &cases, STEPS)) {
            let want = run.segment(o, d, t, &Light::solar(sun), &SINGLE);
            let want_s = run
                .rec2020(&want.inscatter.values)
                .map(|v| v * SOLAR_ILLUMINANCE);
            let want_t = [0, 1, 2].map(|c| want.transmittance[c]);
            let (e, f) = (worst(*s, want_s), worst(*through, want_t));
            assert!(
                e < 0.05 && f < 0.05,
                "light {light} az {azimuth}, {t} m along {d}: in-scatter off by {e}, \
                 transmittance by {f}"
            );
        }
    }
}

/// A level surface 32 km away and the sky pixel just above it: the surface's radiance through the
/// medium against the medium to `near_range` and `AtmosphereSky` past it. The sky beyond 32 km shows through the air, so the reference has a step here
/// too, up to 10% in red under a low light; the medium and the sky add at most 5 points to it,
/// height fog off and on, single scattering on both sides.
#[test]
fn a_distant_surface_meets_the_sky_at_the_horizon() {
    let distance = 32_000.0;
    let below = (EYE.y / distance).atan().to_degrees();
    for atmosphere in [earth(), foggy()] {
        let fog = atmosphere.height_fog.is_some();
        let mut rig = Rig::with_lighting(&atmosphere);
        rig.sky.set_multiple_scattering(false);
        let reference = Reference::new(&atmosphere);
        let (bands, groups) = (
            reference.run(Channels::Rgb),
            reference.run(Channels::Groups),
        );
        let albedo = f64::from(atmosphere.ground_albedo.x);
        let solar = solar_rec2020();
        for (light, azimuth) in [
            (5.0, 0.0),
            (5.0, 90.0),
            (5.0, 180.0),
            (30.0, 0.0),
            (30.0, 90.0),
            (60.0, 0.0),
        ] {
            let sun = dir(light, azimuth);
            rig.frame(Some(sun), EYE);
            let to_ground = dir(-below, 0.0);
            let above = dir(0.05, 0.0);
            let got = segments(
                &rig,
                &[(EYE, distance, to_ground), (EYE, NEAR_RANGE, above)],
                STEPS,
            );
            let lit = transmittance(&rig, &[(EYE + to_ground * distance, f64::INFINITY, sun)])[0];
            let sky = sky_radiance(&rig, EYE, &[above])[0];
            let (ground_s, ground_t) = got[0];
            let (near_s, near_t) = got[1];
            let source = Light::solar(sun);
            let want = bands.segment(EYE, to_ground, distance, &source, &SINGLE);
            let want_s = bands.rec2020(&want.inscatter.values);
            let want_sky = groups.rec2020(&groups.sky(EYE, above, &source, 0.0, &SINGLE).values);
            for c in 0..3 {
                let surface = albedo / std::f64::consts::PI * solar[c] * sun.y * lit[c];
                let ground = ground_s[c] + ground_t[c] * surface;
                let upper = near_s[c] + near_t[c] * sky[c];
                let step = (ground - upper) / upper;
                let want_ground = want_s[c] * SOLAR_ILLUMINANCE + want.transmittance[c] * surface;
                let want_upper = want_sky[c] * SOLAR_ILLUMINANCE;
                let want_step = (want_ground - want_upper) / want_upper;
                assert!(
                    (step - want_step).abs() < 0.05,
                    "fog {fog} light {light} az {azimuth} channel {c}: step {step}, reference \
                     {want_step}"
                );
            }
        }
    }
    assert_clean();
}
