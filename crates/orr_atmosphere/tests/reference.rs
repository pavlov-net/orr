//! The atmosphere against references: the spectrum data, solar illuminance, a homogeneous slab's
//! closed-form transmittance and the zenith sky's color.

#![allow(clippy::print_stderr)]

use orr::math::{DVec3, Vec3};
use orr_atmosphere::reference::{Channels, Light, Precision, Reference, Run};
use orr_atmosphere::spectrum::{SOLAR_COLOR, SOLAR_ILLUMINANCE};
use orr_atmosphere::{Aerosol, Atmosphere, HeightFog};
use orr_color::{delta_uv_1976, luminance};

#[path = "../src/spectrum_data.rs"]
mod spectrum_data;

fn earth() -> Atmosphere {
    Atmosphere::earth(DVec3::ZERO, Vec3::Y)
}

/// Unit direction at an elevation and an azimuth from +x toward +z, in degrees.
fn dir(elevation: f64, azimuth: f64) -> DVec3 {
    let (e, a) = (elevation.to_radians(), azimuth.to_radians());
    DVec3::new(e.cos() * a.cos(), e.sin(), e.cos() * a.sin())
}

/// The numbers inside the braces after `name` in C++ source.
fn cpp_array(src: &str, name: &str) -> Vec<f64> {
    let start = src.find(name).unwrap();
    let open = start + src[start..].find('{').unwrap();
    let close = open + src[open..].find('}').unwrap();
    src[open + 1..close]
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect()
}

#[test]
fn committed_spectrum_data_matches_its_sources() {
    let read = |var| std::fs::read_to_string(std::env::var_os(var).unwrap()).unwrap();
    let demo = read("ORR_SCATTERING_DEMO");
    let constants = read("ORR_SCATTERING_CONSTANTS");
    assert_eq!(
        cpp_array(&demo, "kSolarIrradiance[48]"),
        spectrum_data::SOLAR_IRRADIANCE,
        "solar irradiance"
    );
    assert_eq!(
        cpp_array(&demo, "kOzoneCrossSection[48]"),
        spectrum_data::OZONE_CROSS_SECTION,
        "ozone"
    );
    // Rows of (wavelength, x, y, z) every 5 nm from 360 nm.
    let cie = cpp_array(&constants, "CIE_2_DEG_COLOR_MATCHING_FUNCTIONS[380]");
    assert_eq!(cie.len(), 4 * orr_color::CIE_1931_CMF.len());
    for (i, (row, c)) in cie.chunks(4).zip(&orr_color::CIE_1931_CMF).enumerate() {
        let nm = orr_color::CIE_1931_CMF_FIRST_NM + orr_color::CIE_1931_CMF_STEP_NM * i as f64;
        assert_eq!(row[0], nm, "color matching row {i}");
        assert_eq!(&row[1..], c, "color matching at {nm} nm");
    }
}

#[test]
fn solar_illuminance_from_spectrum() {
    let error = (SOLAR_ILLUMINANCE - 132_600.0).abs() / 132_600.0;
    assert!(error < 1e-3, "{SOLAR_ILLUMINANCE} lx");
    let y = luminance(*SOLAR_COLOR);
    assert!((y - 1.0).abs() < 1e-6, "solar color luminance {y}");
}

/// Uniform fog filling the atmosphere and nothing else.
fn slab(sigma: f32) -> Atmosphere {
    let mut a = earth();
    a.rayleigh.density = 0.0;
    a.aerosol.optical_depth_550 = 0.0;
    a.ozone.column = 0.0;
    a.height_fog = Some(HeightFog {
        density: sigma,
        falloff_height: f32::INFINITY,
        base_height: 0.0,
        albedo: Vec3::ONE,
        droplet_diameter: 10.0,
    });
    a
}

/// The chord through the atmosphere, on the way to its top or the ground, for eyes in the air and
/// in space, over an anchor whose zenith is not +y.
#[test]
fn homogeneous_slab_transmittance() {
    let sigma = 2e-6;
    let mut atmosphere = slab(sigma as f32);
    atmosphere.planet_top = DVec3::new(-900.0, 250.0, 4000.0);
    atmosphere.up = Vec3::new(0.3, -0.5, 0.8).normalize();
    let reference = Reference::new(&atmosphere);
    let run = reference.run(Channels::Groups);
    let sigma = f64::from(sigma as f32);
    let (radius, top) = (
        f64::from(atmosphere.planet_radius),
        f64::from(atmosphere.top_radius),
    );
    let center = atmosphere.planet_top - atmosphere.up.as_dvec3().normalize() * radius;
    let (zenith, side) = (DVec3::X, DVec3::Z);
    for altitude in [1_500.0, 400_000.0] {
        let r = radius + altitude;
        // Distance from the center at which the ray passes it, and which way it leaves.
        for (nearest, falls) in [
            (0.0, true),
            (0.5 * radius, true),
            (radius - 1.0, true),
            (radius + 10.0, true),
            (radius + 60_000.0, true),
            (top + 10.0, true),
            (radius + 10.0, false),
            (0.0, false),
        ] {
            if nearest >= r {
                continue;
            }
            let along = (r * r - nearest * nearest).sqrt();
            let d = zenith * (along / r * if falls { -1.0 } else { 1.0 }) + side * (nearest / r);
            let half = |s: f64| (s * s - nearest * nearest).max(0.0).sqrt();
            // Distances from the point nearest the center.
            let here = if falls { -along } else { along };
            let ground = falls && nearest < radius;
            let enter = here.max(-half(top));
            let exit = if ground { -half(radius) } else { half(top) };
            for t in [10.0, 3_000.0, 900_000.0, 2_500_000.0, f64::INFINITY] {
                let expected = if ground && here + t > exit {
                    0.0
                } else {
                    (-sigma * ((here + t).min(exit) - enter).max(0.0)).exp()
                };
                for v in run.transmittance(center + zenith * r, d, t) {
                    assert!(
                        (v - expected).abs() <= 1e-8 * expected,
                        "{altitude} m, passing {nearest} m from the center, {t} m: {v} vs {expected}"
                    );
                }
            }
        }
    }
}

/// Zenith; 5 deg above the horizon toward, across and away from the light; 30 deg toward
/// it.
fn sky_directions() -> [DVec3; 5] {
    [
        DVec3::Y,
        dir(5.0, 0.0),
        dir(5.0, 90.0),
        dir(5.0, 180.0),
        dir(30.0, 0.0),
    ]
}

const EYE: DVec3 = DVec3::new(0.0, 2.0, 0.0);

#[test]
#[ignore = "takes minutes: `bazelisk test //crates/orr_atmosphere:deep_twilight_test`"]
fn groups_match_spectral_color_in_deep_twilight() {
    groups_match_spectral_color_at(&[-9.0, -12.0]);
}

fn groups_match_spectral_color_at(elevations: &[f64]) {
    let reference = Reference::new(&earth());
    let (spectral, groups) = (
        reference.run(Channels::Spectral),
        reference.run(Channels::Groups),
    );
    let precision = Precision::default();
    let mut worst = 0.0f64;
    for &elevation in elevations {
        let light = Light::solar(dir(elevation, 0.0));
        let sky: Vec<_> = sky_directions()
            .iter()
            .map(|&d| {
                (
                    spectral.sky(EYE, d, &light, 0.0, &precision),
                    groups.sky(EYE, d, &light, 0.0, &precision),
                )
            })
            .collect();
        let max = sky
            .iter()
            .map(|(s, g)| delta_uv_1976(s.xyz, g.xyz))
            .fold(0.0, f64::max);
        let zenith = sky[0].0.xyz[1] * SOLAR_ILLUMINANCE;
        let samples = sky
            .iter()
            .map(|(s, g)| s.samples.max(g.samples))
            .max()
            .unwrap();
        let direct = |run: &Run| run.xyz(&run.transmittance(EYE, light.direction, f64::INFINITY));
        let (ds, dg) = (direct(&spectral), direct(&groups));
        let direct_duv = if ds[1] > 0.0 {
            delta_uv_1976(ds, dg)
        } else {
            0.0
        };
        eprintln!(
            "light {elevation:>5} deg: sky max du'v' {max:.4}, direct {direct_duv:.4}, zenith {zenith:.4e} cd/m^2, {samples} paths"
        );
        assert!(
            direct_duv < 0.005,
            "direct light at {elevation} deg: {direct_duv}"
        );
        worst = worst.max(max);
    }
    assert!(worst < 0.005, "sky du'v' {worst}");
}

#[test]
fn zenith_blue_red_ratio() {
    let mut atmosphere = earth();
    atmosphere.aerosol = Aerosol::continental_average();
    let reference = Reference::new(&atmosphere);
    let (spectral, groups) = (
        reference.run(Channels::Spectral),
        reference.run(Channels::Groups),
    );
    // Both resolutions trace the same paths, so the difference of their ratios has a standard
    // deviation below 0.02 at this count.
    let precision = Precision {
        max_samples: 96,
        ..Precision::default()
    };
    let elevations = [60.0, 30.0, 10.0, 2.0];
    for e in elevations {
        let light = Light::solar(dir(e, 0.0));
        let ratio = |run: &Run| {
            let c = run.rec2020(&run.sky(EYE, DVec3::Y, &light, 0.0, &precision).values);
            c[2] / c[0]
        };
        let (s, g) = (ratio(&spectral), ratio(&groups));
        eprintln!("light {e} deg: zenith blue/red spectral {s:.4}, groups {g:.4}");
        assert!(
            (s - g).abs() < 0.1,
            "light {e} deg: spectral {s}, groups {g}"
        );
    }
}

/// The three Rec.2020 bands of the medium's `sample` and finite `t` against spectral on
/// horizontal segments: prints the worst in-scatter and transmitted-sunlight color error
/// per light elevation and length over the aerosol presets.
#[test]
#[ignore = "measurement: `bazelisk test //crates/orr_atmosphere:segment_colors_test`"]
fn rgb_bands_on_segments() {
    let presets = [
        Aerosol::default(),
        Aerosol::clean_continental(),
        Aerosol::continental_average(),
        Aerosol::urban(),
        Aerosol::desert(),
        Aerosol::maritime_clean(),
    ];
    let precision = Precision::default();
    let references: Vec<Reference> = presets
        .iter()
        .map(|&aerosol| Reference::new(&Atmosphere { aerosol, ..earth() }))
        .collect();
    for elevation in [5.0, 30.0] {
        let light = Light::solar(dir(elevation, 0.0));
        for length in [1_000.0, 5_000.0, 30_000.0] {
            let (mut inscatter, mut transmitted) = (0.0f64, 0.0f64);
            for reference in &references {
                let (spectral, rgb) = (
                    reference.run(Channels::Spectral),
                    reference.run(Channels::Rgb),
                );
                for azimuth in [0.0, 90.0, 180.0] {
                    let view = dir(0.0, azimuth);
                    let s = spectral.segment(EYE, view, length, &light, &precision);
                    let r = rgb.segment(EYE, view, length, &light, &precision);
                    inscatter = inscatter.max(delta_uv_1976(s.inscatter.xyz, r.inscatter.xyz));
                    transmitted = transmitted.max(delta_uv_1976(
                        spectral.xyz(&s.transmittance),
                        rgb.xyz(&r.transmittance),
                    ));
                }
            }
            eprintln!(
                "light {elevation} deg, {length} m: in-scatter du'v' {inscatter:.4}, transmitted sunlight {transmitted:.4}"
            );
        }
    }
}

/// `bazelisk test //crates/orr_atmosphere:reference_slow_test` runs these.
mod slow {
    use super::*;

    #[test]
    #[ignore = "slow"]
    fn groups_match_spectral_color() {
        groups_match_spectral_color_at(&[30.0, 10.0, 5.0, 2.0, 0.0, -2.0, -4.0, -6.0]);
    }
}
