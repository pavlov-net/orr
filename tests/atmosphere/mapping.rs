#![allow(clippy::print_stderr)]

//! LUT parameterization round trips, f32 altitudes and lighting's froxel material encoding of
//! the medium on the GPU.

use orr_atmosphere::{Atmosphere, MULTIPLE_SCATTERING_SIZE, SKY_VIEW_SIZE, TRANSMITTANCE_SIZE};
use orr_math::{DVec3, Vec3};
use orr_scene::testing::assert_clean;
use tests::atmosphere::{Probe, Rig, dir, foggy, probe};

fn texels(size: [u32; 2]) -> u32 {
    size[0] * size[1]
}

#[test]
fn lut_parameterizations_round_trip() {
    let atmosphere = Atmosphere::earth(DVec3::ZERO, Vec3::Y);
    let mut rig = Rig::new(&atmosphere);
    rig.frame(Some(dir(30.0, 0.0)), DVec3::new(0.0, 2.0, 0.0));
    let block = rig.block();
    let radius = f64::from(atmosphere.planet_radius);

    for (entry, n) in [
        ("transmittance_texels", texels(TRANSMITTANCE_SIZE)),
        (
            "multiple_scattering_texels",
            MULTIPLE_SCATTERING_SIZE.iter().product(),
        ),
    ] {
        let out = probe(
            block,
            entry,
            n.into(),
            Probe {
                threads: n,
                ..Probe::default()
            },
        );
        let worst = out.iter().map(|t| t[2].max(t[3])).fold(0.0f32, f32::max);
        assert!(worst < 1e-2, "{entry}: round trip off by {worst} texels");
        if entry == "transmittance_texels" {
            let size = TRANSMITTANCE_SIZE;
            // The last column is the horizon: the ray grazes the ground.
            for row in 0..size[1] {
                let t = out[(row * size[0] + size[0] - 1) as usize];
                let (h, mu) = (f64::from(t[0]), f64::from(t[1]));
                let horizon = -(h * (2.0 * radius + h)).sqrt() / (radius + h);
                assert!(
                    (mu - horizon).abs() < 1e-4,
                    "row {row} at {h} m: last column {mu}, horizon {horizon}"
                );
            }
        }
    }

    // The horizon sits between rows 99 and 100 at every eye altitude, in space too. There the rows
    // above it cover the limb alone, so f32's rounding of an angle is more of a row.
    let n = texels(SKY_VIEW_SIZE);
    for (altitude, tolerance) in [
        (2.0, 1e-2),
        (1000.0, 1e-2),
        (50_000.0, 1e-2),
        (400_000.0, 0.1),
    ] {
        let out = probe(
            block,
            "sky_view_texels",
            n.into(),
            Probe {
                threads: n,
                light: rig.render(DVec3::Y * altitude),
                ..Probe::default()
            },
        );
        let worst = out.iter().map(|t| t[3]).fold(0.0f32, f32::max);
        assert!(
            worst < tolerance,
            "sky view at {altitude} m: round trip off by {worst} texels"
        );
        let h = altitude;
        let horizon = -(h * (2.0 * radius + h)).sqrt() / (radius + h);
        let mid = SKY_VIEW_SIZE[1] / 2;
        for col in 0..SKY_VIEW_SIZE[0] {
            let above = out[((mid - 1) * SKY_VIEW_SIZE[0] + col) as usize][1];
            let below = out[(mid * SKY_VIEW_SIZE[0] + col) as usize][1];
            assert!(
                f64::from(above) > horizon && f64::from(below) < horizon,
                "sky view at {altitude} m, column {col}: rows either side of the horizon at \
                 {above} and {below}, horizon {horizon}"
            );
        }
    }
    assert_clean();
}

/// Altitude and zenith in f32 on the GPU against f64, over a 32 km world around the focus, for
/// focuses near the planet top and a quarter of the planet from it.
#[test]
fn altitudes_against_f64() {
    let top = DVec3::new(12_345.678, -40.25, -20_000.5);
    let atmosphere = Atmosphere::earth(top, Vec3::new(0.1, 1.0, 0.05).normalize());
    let radius = f64::from(atmosphere.planet_radius);
    let mut rig = Rig::new(&atmosphere);
    let up = atmosphere.up.as_dvec3().normalize();
    let center = top - up * radius;

    for zenith in [up, (up + DVec3::X).normalize(), DVec3::NEG_Z] {
        let east = zenith.cross(DVec3::new(0.3, 0.1, 0.9)).normalize();
        let north = east.cross(zenith);
        let middle = center + zenith * radius;
        let mut world = Vec::new();
        for i in 0..=16 {
            for j in 0..=16 {
                for altitude in [0.0, 1.5, 120.0, 2_000.0, 10_000.0] {
                    let x = -16_000.0 + 2_000.0 * f64::from(i);
                    let z = -16_000.0 + 2_000.0 * f64::from(j);
                    world.push(middle + east * x + north * z + zenith * altitude);
                }
            }
        }
        rig.frame(None, middle + east * 15_000.0 - north * 14_000.0);
        let render: Vec<[f32; 4]> = world.iter().map(|&p| rig.render(p)).collect();
        let n = render.len() as u32;
        let out = probe(
            rig.block(),
            "altitude",
            n.into(),
            Probe {
                threads: n,
                count: n,
                input: &render,
                ..Probe::default()
            },
        );
        let (mut height, mut angle) = (0.0f64, 0.0f64);
        for (p, o) in world.iter().zip(&out) {
            let q = *p - center;
            height = height.max((f64::from(o[3]) - (q.length() - radius)).abs());
            let z = DVec3::new(o[0].into(), o[1].into(), o[2].into());
            angle = angle.max(z.distance(q.normalize()));
        }
        eprintln!("zenith {zenith}: altitude off by {height:.4} m, zenith by {angle:.2e}");
        assert!(
            height < 1.0 && angle < 1e-6,
            "altitude {height} m, zenith {angle}"
        );
    }
    assert_clean();
}

/// The eye is above the atmosphere and a quarter turn from the focus. One ray misses the
/// atmosphere, one ends on the ground and one grazes the planet through the air.
#[test]
fn sky_shadows_follow_the_sphere_from_orbit() {
    let atmosphere = Atmosphere::earth(DVec3::ZERO, Vec3::Y);
    let mut rig = Rig::new(&atmosphere);
    rig.frame(None, DVec3::ZERO);
    let r = f64::from(atmosphere.planet_radius);
    let top = f64::from(atmosphere.top_radius);
    let orbit = r + 400_000.0;
    let eye = DVec3::X * orbit - DVec3::Y * r;
    let tangent = (r + top) / 2.0;
    let chord = |radius: f64| (radius * radius - tangent * tangent).sqrt();
    let ray = DVec3::new(-chord(orbit), tangent, 0.0) / orbit;
    let input = [DVec3::X, -DVec3::X, ray].map(|d| d.as_vec3().extend(0.0).to_array());
    let out = probe(
        rig.block(),
        "sky_end",
        3,
        Probe {
            threads: 3,
            count: 3,
            input: &input,
            light: rig.render(eye),
            ..Probe::default()
        },
    );
    assert_eq!(out[0], [0.0; 4]);
    let [x, y, z, height] = out[1];
    assert!(Vec3::new(x, y, z).distance(Vec3::X) < 1e-6);
    assert!((height - 400_000.0).abs() < 1.0, "{height} m");
    assert_eq!(out[2][..3], [0.0; 3]);
    assert!((f64::from(out[2][3]) - (chord(orbit) + chord(top))).abs() < 5.0);
    assert_clean();
}

/// The default atmosphere with height fog, at altitudes through the fog: in-scatter 2 to 20
/// degrees from the light through lighting's froxel material encoding within 1% of the
/// unencoded medium's, per channel.
#[test]
fn froxel_material_keeps_three_component_inscatter() {
    let mut rig = Rig::new(&foggy());
    rig.frame(Some(dir(30.0, 0.0)), DVec3::new(0.0, 2.0, 0.0));
    let mut input = Vec::new();
    for h in [2.0f32, 50.0, 300.0, 1000.0, 3000.0] {
        for k in 0..=18 {
            let angle = (2.0 + k as f32).to_radians();
            input.push([h, angle.cos(), 0.0, 0.0]);
        }
    }
    let n = input.len() as u32;
    let out = probe(
        rig.block(),
        "froxel_packing",
        2 * u64::from(n),
        Probe {
            threads: n,
            count: n,
            input: &input,
            ..Probe::default()
        },
    );
    for (i, case) in input.iter().enumerate() {
        let (exact, packed) = (out[2 * i], out[2 * i + 1]);
        for c in 0..3 {
            let error = (packed[c] - exact[c]).abs() / exact[c];
            assert!(
                error < 0.01,
                "at {} m, cosine {}: channel {c} {} against {}",
                case[0],
                case[1],
                packed[c],
                exact[c]
            );
        }
    }
    assert_clean();
}
