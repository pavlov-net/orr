//! The clouds as real time marches them against the path-traced reference, and the parts the march
//! reads against marches of their own.

use orr_atmosphere::presets::solar_disc;
use orr_atmosphere::{Atmosphere, Clouds, Ground, Wind};
use orr_math::{DMat3, DVec2, DVec3, Vec3};
use orr_scene::DirectionalLight;
use tests::clouds::{Rig, Setup, airless, dir, earth};
use tests::gpu::assert_clean;

const RADIUS: f64 = 6_360_000.0;
/// Rays along one side of a view's square.
const SIDE: usize = 24;

/// Point `i` of a spiral by the golden angle about the y axis, at height `y` on the unit sphere.
fn spiral(i: u32, y: f64) -> DVec3 {
    let turn = f64::from(i) * std::f64::consts::PI * (3.0 - 5f64.sqrt());
    let s = (1.0 - y * y).sqrt();
    DVec3::new(s * turn.cos(), y, s * turn.sin())
}

/// At the base a ray either hits the ground or reenters the shell beyond the horizon.
#[test]
fn rays_starting_on_the_cloud_boundaries() {
    let clouds = Clouds::default();
    let rig = Rig::at_clock(&airless(), &clouds, 0.0);
    let (base, top) = (clouds.bottom, clouds.top);
    let rays = [
        [base, -1.0, 0.0, 0.0],
        [base, -0.01, 0.0, 0.0],
        [base, 0.0, 0.0, 0.0],
        [top, 0.0, 0.0, 0.0],
        [top, -1.0, 0.0, 0.0],
    ];
    let spans = rig.probe("shell", &rays, Vec3::ZERO, 0.0, 0);
    let r = RADIUS + f64::from(base);
    let tangent = ((RADIUS + f64::from(top)).powi(2) - r * r).sqrt();
    assert!(spans[0][1] <= spans[0][0]);
    assert!((f64::from(spans[1][0]) - 0.02 * r).abs() < 0.1);
    assert!(spans[1][1] > spans[1][0]);
    assert_eq!(spans[2][0], 0.0);
    assert!((f64::from(spans[2][1]) - tangent).abs() < 0.1);
    assert!(spans[3][1] <= spans[3][0]);
    assert!((spans[4][1] - (top - base)).abs() < 0.01);
    assert_clean();
}

/// Without air, clouds or a sun, the reference sky is the airglow, brighter toward the horizon as the
/// ray crosses its layer at more of a slant, over an even background of half its brightness overhead.
#[test]
fn the_reference_sky_keeps_the_airglow() {
    let air = Atmosphere {
        night_background: true,
        ..airless()
    };
    let clouds = Clouds {
        cover: -30.0,
        ice: -1.0,
        ..Clouds::default()
    };
    let rig = Rig::new(&air, &clouds, dir(-60.0, 0.0), DVec3::ZERO);
    let elevations = [90.0, 40.0, 15.0, 5.0];
    let rays = elevations.map(|e| dir(e, 0.0).as_vec3().extend(0.0).to_array());
    let eye = rig.render(DVec3::new(0.0, 10.0, 0.0));
    let sky = rig.probe("reference", &rays, eye, 0.0, 0);
    let overhead = luminance(&sky[0]);
    assert!(overhead > 0.0);
    for (elevation, c) in elevations.into_iter().zip(&sky) {
        let sine = RADIUS / (RADIUS + 90_000.0) * elevation.to_radians().cos();
        let want = (2.0 / (1.0 - sine * sine).sqrt() + 1.0) / 3.0;
        let got = luminance(c) / overhead;
        assert!(
            (got / want - 1.0).abs() < 1e-3,
            "{elevation}: {got} against {want}"
        );
    }
    assert_clean();
}

/// The means over the four quarters of a [`SIDE`]-square image's luminance.
fn quarters(image: &[f64]) -> [f64; 4] {
    let mut sums = [0.0; 4];
    for (i, v) in image.iter().enumerate() {
        let (x, y) = (i % SIDE, i / SIDE);
        sums[(2 * x / SIDE) + 2 * (2 * y / SIDE)] += v;
    }
    sums.map(|s| s * 4.0 / (SIDE * SIDE) as f64)
}

fn luminance(c: &[f32; 4]) -> f64 {
    f64::from(c[0]) * 0.2627 + f64::from(c[1]) * 0.6780 + f64::from(c[2]) * 0.0593
}

/// Moving through empty space along a ray leaves the same cloud in view. Fixed step
/// boundaries make its brightness oscillate as the eye approaches.
#[test]
fn approaching_a_cloud_keeps_its_brightness() {
    let clouds = Clouds {
        cover: 30.0,
        ice: -1.0,
        ..Clouds::default()
    };
    let rig = Rig::new(&airless(), &clouds, dir(60.0, 0.0), DVec3::ZERO);
    let ray = dir(-15.0, 0.0);
    let rays = vec![ray.as_vec3().extend(0.0).to_array(); 2048];
    let means: Vec<_> = (0..16)
        .map(|i| {
            let height = 10_000.0 - 50.0 * f64::from(i);
            let eye = ray * (height / ray.y);
            let seen = rig.probe("seen", &rays, rig.render(eye), 0.0, 0);
            seen.iter().map(luminance).sum::<f64>() / seen.len() as f64
        })
        .collect();
    let mean = means.iter().sum::<f64>() / means.len() as f64;
    assert!(
        means.iter().all(|v| (v / mean - 1.0).abs() < 0.03),
        "luminance along the ray in nits: {means:.0?}"
    );
    assert_clean();
}

/// From below the bases and just above the tops, gaps in broken clouds stay clear.
#[test]
fn gaps_between_nearby_clouds_match_a_fine_march() {
    let clouds = Clouds {
        ice: -1.0,
        ..Clouds::default()
    };
    let rig = Rig::at_clock(&airless(), &clouds, 0.0);
    let n = 2048;
    for (altitude, sign, tolerance) in [(2.0, 1.0, 0.007), (4_500.0, -1.0, 0.021)] {
        let eye = rig.render(DVec3::Y * altitude);
        let rays: Vec<_> = (0..n)
            .map(|i| {
                let up = sign * (0.08 + 0.4 * f64::from(i) / f64::from(n));
                spiral(i, up).as_vec3().extend(0.0).to_array()
            })
            .collect();
        let fine = rig.probe("through", &rays, eye, 0.0, 0);
        let mut seen = vec![0.0; rays.len()];
        for batch in 0..16 {
            let out = rig.probe("seen", &rays, eye, 1e-3, batch);
            for (sum, pixel) in seen.iter_mut().zip(out) {
                *sum += f64::from(pixel[3]) / 16.0;
            }
        }
        let error = seen
            .iter()
            .zip(fine)
            .map(|(a, b)| (a - f64::from(b[0])).abs())
            .sum::<f64>()
            / f64::from(n);
        assert!(
            error < tolerance,
            "from {altitude} m, mean absolute error in transmittance {error:.4}"
        );
    }
    assert_clean();
}

#[test]
fn the_march_agrees_with_the_path_traced_reference() {
    let eye = DVec3::new(0.0, 400_000.0, 0.0);
    let mut report = Vec::new();
    // The last is the largest relative error of a quarter view's mean. The slab tables hold sheets
    // exactly; the light in broken cloud they approximate, over a wider noise of the reference.
    for (cover, ice, elevation, view, tolerance) in [
        // Overcast: slabs as flat as the slab tables' own.
        (30.0, 0.0, 60.0, -90.0, 0.1),
        (30.0, 0.0, 20.0, -90.0, 0.1),
        (1.5, 0.0, 60.0, -90.0, 0.2),
        (0.0, 0.0, 60.0, -90.0, 0.25),
        (1.5, 0.0, 20.0, -90.0, 0.2),
        (0.0, 0.0, 20.0, -90.0, 0.25),
        (1.5, 0.0, 40.0, -35.0, 0.2),
        // Ice alone.
        (-30.0, 1.0, 40.0, -90.0, 0.2),
    ] {
        let clouds = Clouds {
            cover,
            ice,
            ..Clouds::default()
        };
        let forward = dir(view, 0.0);
        let rig = Rig::new(
            &airless(),
            &clouds,
            dir(elevation, 40.0),
            DVec3::new(0.0, 0.0, 0.0),
        );
        // A square 24 degrees wide: about 170 km across under the eye.
        let across = DVec3::Z;
        let along = forward.cross(across).normalize();
        let step = 24f64.to_radians() / SIDE as f64;
        let input: Vec<[f32; 4]> = (0..SIDE * SIDE)
            .map(|i| {
                let [x, y] = [i % SIDE, i / SIDE]
                    .map(|c| ((c as f64 + 0.5) / SIDE as f64 - 0.5) * SIDE as f64 * step);
                (forward + across * x + along * y)
                    .normalize()
                    .as_vec3()
                    .extend(0.0)
                    .to_array()
            })
            .collect();
        let mean = |entry, draws: u32| {
            let mut sum = vec![0.0; input.len()];
            for batch in 0..draws {
                let out = rig.probe(entry, &input, rig.render(eye), 1e-4, batch);
                for (s, c) in sum.iter_mut().zip(&out) {
                    *s += luminance(c) / f64::from(draws);
                }
            }
            quarters(&sum)
        };
        let marched = mean("seen", 16);
        let traced = mean("reference", 128);
        let close = marched
            .iter()
            .zip(&traced)
            .all(|(m, t)| (m / t - 1.0).abs() < tolerance);
        report.push((
            close,
            format!(
                "cover {cover}, ice {ice}, sun at {elevation}, view at {view}: \
                 {marched:.0?} nits marched, {traced:.0?} traced"
            ),
        ));
    }
    assert!(report.iter().all(|r| r.0), "{report:#?}");
    assert_clean();
}

/// Faint steps lit in proportion to what they hide leave the light's mean as it is with every step
/// lit, also toward a low sun, where thin cloud is brightest.
#[test]
fn lighting_faint_steps_by_chance_keeps_the_mean() {
    for (eye, cover, sun, view) in [
        (300.0, 0.0, 5.0, 8.0),
        (300.0, -1.0, 3.0, 5.0),
        (300.0, 0.0, 60.0, 50.0),
        (400_000.0, 0.0, 5.0, -35.0),
        (400_000.0, 0.0, 60.0, -90.0),
    ] {
        let clouds = Clouds {
            cover,
            ..Clouds::default()
        };
        let rig = Rig::new(&airless(), &clouds, dir(sun, 0.0), DVec3::ZERO);
        let input: Vec<[f32; 4]> = (0..64 * 64)
            .map(|i| {
                let [x, y] = [i % 64, i / 64].map(|k| (f64::from(k) + 0.5) / 64.0 - 0.5);
                dir(view + 10.0 * y, 40.0 * x)
                    .as_vec3()
                    .extend(0.0)
                    .to_array()
            })
            .collect();
        let mean = |entry| {
            (0..64)
                .flat_map(|batch| rig.probe(entry, &input, rig.render(DVec3::Y * eye), 1e-3, batch))
                .map(|c| luminance(&c))
                .sum::<f64>()
        };
        let (some, all) = (mean("seen"), mean("seen_all_lit"));
        assert!(
            all > 0.0 && (some / all - 1.0).abs() < 0.003,
            "from {eye} m, cover {cover}, sun at {sun}, view at {view}: {:.5} of the light",
            some / all
        );
    }
    assert_clean();
}

/// Noise finer than the footprint counts by its distribution, so the mean over the planet does not
/// change with the footprint it is read at, nor while the noise's coarsest scale is halfway to its next
/// generation.
#[test]
fn a_coarse_look_has_the_mean_of_a_fine_one() {
    // Over the whole planet, whose surface cuts the tiling noise everywhere.
    let n = 400_000;
    let input: Vec<[f32; 4]> = (0..n)
        .map(|i| {
            let z = 1.0 - (2.0 * f64::from(i) + 1.0) / f64::from(n);
            let up = spiral(i, z).as_vec3();
            up.extend(1_200.0 + 350.0 * (i % 16) as f32).to_array()
        })
        .collect();
    let mean = |rig: &Rig, width| {
        let out = rig.probe("extinction", &input, Default::default(), width, 0);
        out.iter().map(|c| f64::from(c[0])).sum::<f64>() / out.len() as f64
    };
    let [rig, later] =
        [0.0, 83_500.0].map(|clock| Rig::at_clock(&airless(), &Clouds::default(), clock));
    let fine = mean(&rig, 2.0);
    let changed = mean(&later, 2.0) / fine;
    assert!(
        (changed - 1.0).abs() < 0.05,
        "between generations the clouds have {changed:.3} of their extinction"
    );
    let coarse = [100.0, 1_000.0, 10_000.0, 100_000.0].map(|width| mean(&rig, width) / fine);
    assert!(
        coarse.iter().all(|c| (c - 1.0).abs() < 0.1),
        "from 100 m to 100 km wide the clouds have {coarse:.3?} of their extinction at 2 m"
    );
    assert_clean();
}

/// With uniform ice cover and the finer scales filtered out, only the coarse noise shapes the clouds.
#[test]
fn cloud_shapes_do_not_repeat_one_tile_away() {
    let clouds = Clouds {
        cover: -30.0,
        ice: 1.0,
        ..Clouds::default()
    };
    let rig = Rig::at_clock(&airless(), &clouds, 0.0);
    let n = 8192;
    let points: Vec<_> = (0..n)
        .flat_map(|i| {
            let angle = std::f32::consts::TAU * i as f32 / n as f32;
            [-1.0, 1.0].map(|side| [angle.cos(), angle.sin(), side, 10_500.0])
        })
        .collect();
    let out = rig.probe("tile", &points, Vec3::ZERO, 15_000.0, 0);
    let mean = out.iter().map(|p| f64::from(p[0])).sum::<f64>() / out.len() as f64;
    let variance = out
        .iter()
        .map(|p| (f64::from(p[0]) - mean).powi(2))
        .sum::<f64>();
    let difference = out
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[a, b]| f64::from(a[0] - b[0]).powi(2))
        .sum::<f64>();
    let correlation = 1.0 - difference / variance;
    assert!(
        correlation.abs() < 0.35,
        "correlation one tile apart: {correlation:.3}"
    );
    assert_clean();
}

/// Clouds as wide as the noise's finer scales are gone within the hour, those as wide as its coarsest are
/// not.
#[test]
fn small_clouds_live_shorter_than_wide_ones() {
    let read = |clock, width| {
        let n = 40_000;
        let input: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let z = 1.0 - (2.0 * f64::from(i) + 1.0) / f64::from(n);
                let up = spiral(i, z);
                up.as_vec3().extend(1_800.0).to_array()
            })
            .collect();
        Rig::at_clock(&airless(), &Clouds::default(), clock).probe(
            "extinction",
            &input,
            Vec3::ZERO,
            width,
            0,
        )
    };
    // How much of the small shapes, or else of the wide ones, stay after a while.
    let kept = |after: f64, small: bool| {
        let [a, b] = [0.0, after].map(|clock| {
            let wide = read(clock, 5_000.0);
            let v: Vec<f64> = if small {
                let fine = read(clock, 2.0);
                fine.iter()
                    .zip(&wide)
                    .map(|(f, w)| f64::from(f[0] - w[0]))
                    .collect()
            } else {
                wide.iter().map(|w| f64::from(w[0])).collect()
            };
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            v.into_iter().map(|x| x - mean).collect::<Vec<_>>()
        });
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        dot(&a, &b) / (dot(&a, &a) * dot(&b, &b)).sqrt()
    };
    let (minute, hour, wide) = (kept(60.0, true), kept(3_600.0, true), kept(3_600.0, false));
    assert!(
        minute > 0.6 && hour < 0.3 && wide > 0.8,
        "small clouds keep {minute:.2} of their shape for a minute and {hour:.2} for an hour, wide \
         ones {wide:.2} for an hour"
    );
    assert_clean();
}

/// Hours of wind bring the clouds that would stand upwind in still air: water with the wind below, ice
/// with the wind aloft.
#[test]
fn the_wind_carries_the_clouds() {
    let hours = 7.0 * 3_600.0;
    let low = Vec3::new(3.0, 9.0, -6.0);
    let high = Vec3::new(-11.0, 25.0, 14.0);
    let of = |cover, low, high| Clouds {
        cover,
        wind: Wind { low, high },
        ..Clouds::default()
    };
    // Where the winds differ, water leans with the shear, which is not the same upwind.
    for (name, clouds, turn, altitude) in [
        ("water", of(1.0, low, low), low, 1_800.0),
        ("ice", of(-50.0, low, high), high, 10_500.0),
    ] {
        let turn = turn.as_dvec3();
        let back = DMat3::from_axis_angle(turn.normalize(), -turn.length() / RADIUS * hours);
        let n = 20_000;
        let points = |turned: DMat3| -> Vec<[f32; 4]> {
            (0..n)
                .map(|i| {
                    let z = 1.0 - (2.0 * f64::from(i) + 1.0) / f64::from(n);
                    let up = turned * spiral(i, z);
                    up.as_vec3().extend(altitude).to_array()
                })
                .collect()
        };
        let read = |wind, turned| {
            let clouds = Clouds { wind, ..clouds };
            Rig::at_clock(&airless(), &clouds, hours).probe(
                "extinction",
                &points(turned),
                Vec3::ZERO,
                500.0,
                0,
            )
        };
        let (now, upwind, unmoved) = (
            read(clouds.wind, DMat3::IDENTITY),
            read(Wind::CALM, back),
            read(Wind::CALM, DMat3::IDENTITY),
        );
        let apart = |b: &[[f32; 4]]| {
            let sum =
                |f: &dyn Fn(usize) -> f32| (0..now.len()).map(|i| f64::from(f(i))).sum::<f64>();
            sum(&|i| (now[i][0] - b[i][0]).abs()) / sum(&|i| now[i][0])
        };
        let (carried, still) = (apart(&upwind), apart(&unmoved));
        assert!(
            carried < 0.02 && still > 0.5,
            "{name} is {carried:.4} of its extinction from what is upwind, {still:.3} from what \
             is here"
        );
    }
    assert_clean();
}

/// A view ray's layer says how far the wind has moved the clouds it sees since the last frame.
#[test]
fn a_layer_moves_with_its_wind() {
    let since = 40.0;
    let low = Vec3::new(3.0, 9.0, -6.0);
    let high = Vec3::new(-11.0, 25.0, 14.0);
    for (name, cover, turn) in [("water", 1.0, low), ("ice", -50.0, high)] {
        let clouds = Clouds {
            cover,
            wind: if name == "water" {
                Wind { low, high: low }
            } else {
                Wind { low, high }
            },
            ..Clouds::default()
        };
        let rig = Rig::at_clocks(&airless(), &clouds, &[1_000.0, 1_000.0 + since]);
        let eye = DVec3::new(0.0, 10.0, 0.0);
        let rays: Vec<[f32; 4]> = (0..2_000)
            .map(|i| {
                spiral(i, 0.1 + 0.9 * (f64::from(i) + 0.5) / 2_000.0)
                    .as_vec3()
                    .extend(0.0)
                    .to_array()
            })
            .collect();
        let seen = rig.probe("moved", &rays, rig.render(eye), 1e-3, 0);
        let mut met = 0;
        for (ray, s) in rays.iter().zip(&seen).filter(|(_, s)| s[3] > 0.0) {
            met += 1;
            let dir = DVec3::new(ray[0].into(), ray[1].into(), ray[2].into());
            // The planet's top is the world's origin.
            let from_center = eye + dir * f64::from(s[3]) + DVec3::Y * RADIUS;
            let expected = turn.as_dvec3().cross(from_center / RADIUS) * since;
            let got = DVec3::new(s[0].into(), s[1].into(), s[2].into());
            assert!(
                got.distance(expected) < 1e-3 * expected.length(),
                "{name} along {dir} moved {got}, its wind {expected}"
            );
        }
        assert!(met > 200, "only {met} rays met {name}");
    }
    assert_clean();
}

/// Wherever there is cloud, the bounds the march skips steps by allow it, from as far away as they
/// reach, and they rule out much of the clear air.
#[test]
fn bounds_allow_every_cloud_in_reach() {
    // The wind has parted the ice from the water by the later clocks.
    for (cover, clock) in [(-1.0, 0.0), (0.0, 40_000.0), (1.0, 400_000.0)] {
        let clouds = Clouds {
            cover,
            wind: Wind {
                low: Vec3::new(2.0, 7.0, -3.0),
                high: Vec3::new(-9.0, 25.0, 8.0),
            },
            ..Clouds::default()
        };
        let rig = Rig::at_clock(&airless(), &clouds, clock);
        let n = 1_000_000;
        let input: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let z = 1.0 - (2.0 * f64::from(i) + 1.0) / f64::from(n);
                let up = spiral(i, z).as_vec3();
                let share = (i % 64) as f32 / 64.0;
                let altitude = clouds.bottom + share * (clouds.top - clouds.bottom);
                up.extend(altitude).to_array()
            })
            .collect();
        for reach in [0.0, 30_000.0, 68_000.0] {
            let out = rig.probe("bounds", &input, Vec3::X * reach, 2.0, 0);
            let missed = out.iter().filter(|c| c[0] > 0.0 && c[1] == 0.0).count();
            let clear = out.iter().filter(|c| c[0] == 0.0).count();
            let ruled = out.iter().filter(|c| c[1] == 0.0).count();
            assert!(
                missed == 0 && ruled as f64 > 0.3 * clear as f64,
                "cover {cover}, {reach} m away: {missed} clouds ruled out, and {ruled} of {clear} \
                 clear points"
            );
        }
    }
    assert_clean();
}

/// So do the bounds where the ground moves the air.
#[test]
fn bounds_allow_every_cloud_over_mountains() {
    let heights = relief(ranges);
    let clouds = Clouds {
        cover: -1.5,
        wind: Wind::over(Vec3::Y, Vec3::X * 14.0, Vec3::new(35.0, 0.0, 10.0)),
        ..Clouds::default()
    };
    let rig = Rig::over(&airless(), &clouds, DVec3::Y, &ground(&heights), &[3000.0]);
    let input: Vec<[f32; 4]> = (0..1_000_000)
        .map(|i| {
            let at = DVec2::new(f64::from(i % 1000), f64::from(i / 1000)) * 400.0 - 200_000.0;
            over(at, 900.0 + f64::from(i % 64) / 64.0 * 12_100.0)
        })
        .collect();
    for reach in [0.0, 3000.0, 30_000.0] {
        let out = rig.probe("bounds", &input, Vec3::X * reach, 2.0, 0);
        let missed = out.iter().filter(|c| c[0] > 0.0 && c[1] == 0.0).count();
        let ruled = out.iter().filter(|c| c[1] == 0.0).count();
        assert!(
            missed == 0 && ruled > 100_000,
            "{reach} m away: {missed} clouds ruled out, and {ruled} points"
        );
    }
    assert_clean();
}

/// What the sun shadow maps let through against marches toward the sun, from the ground up to
/// inside the clouds, over 200 km around the focus.
#[test]
fn shadow_maps_hold_the_depth_toward_the_sun() {
    for elevation in [70.0, 25.0] {
        let to_sun = dir(elevation, 30.0);
        let rig = Rig::new(&airless(), &Clouds::default(), to_sun, DVec3::ZERO);
        let n = 48;
        let input: Vec<[f32; 4]> = (0..n * n)
            .map(|i| {
                let x = f64::from(i % n) * 4_137.3 - 97_000.0;
                let z = f64::from(i / n) * 4_091.7 - 97_000.0;
                let altitude = f64::from(i % 5) * 700.0;
                let up = DVec3::new(x, RADIUS, z).normalize();
                rig.render(up * (RADIUS + altitude) - DVec3::Y * RADIUS)
                    .extend(0.0)
                    .to_array()
            })
            .collect();
        let out = rig.probe("shadow", &input, to_sun.as_vec3(), 0.0, 0);
        let [mapped, marched] = [0, 1].map(|k| {
            out.iter()
                .map(|c| f64::from((-c[k]).exp()))
                .collect::<Vec<_>>()
        });
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let error = mapped
            .iter()
            .zip(&marched)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / mapped.len() as f64;
        let (mapped, marched) = (mean(&mapped), mean(&marched));
        assert!(
            (mapped - marched).abs() < 0.02 && error < 0.08,
            "sun at {elevation}: {mapped:.3} let through by the maps, {marched:.3} by marches, \
             {error:.3} apart on average"
        );
    }
    assert_clean();
}

/// Where a shadow ends, half a lit footprint lets half the sun through even if the rest is opaque.
#[test]
fn shadow_maps_filter_the_transmitted_light() {
    let rig = Rig::new(&airless(), &Clouds::default(), DVec3::Y, DVec3::ZERO);
    let input: Vec<_> = (0..4096)
        .flat_map(|i| {
            let x = ((i % 64) - 32) as f32 * 7.0;
            let y = ((i / 64) - 32) as f32 * 7.0;
            [
                (0.0, 0.0),
                (-0.5, -0.5),
                (0.5, -0.5),
                (-0.5, 0.5),
                (0.5, 0.5),
            ]
            .map(|(dx, dy)| [x + dx, y + dy, 0.0, 0.0])
        })
        .collect();
    let out = rig.probe("sunlight", &input, rig.render(DVec3::ZERO), 0.0, 0);
    let mut edge = false;
    for group in out.chunks_exact(5) {
        let mean = group[1..].iter().map(|s| s[0]).sum::<f32>() * 0.25;
        edge |= (group[1][0] - group[4][0]).abs() > 0.5;
        for &light in &group[0][..2] {
            assert!((light - mean).abs() < 0.001, "{light} vs {mean}");
        }
    }
    assert!(edge);
    assert_clean();
}

/// Over a perfectly white surface a conservative slab cannot add to the reflected flux.
/// Over black, its upward radiance fills half of the air's phase integral.
#[test]
fn cloud_reflection_accounts_for_the_ground_already_in_the_sky() {
    let clouds = Clouds {
        cover: 30.0,
        ice: -1.0,
        ..Clouds::default()
    };
    for white in [false, true] {
        let mut air = airless();
        if white {
            air.ground_albedo = Vec3::ONE;
        }
        let rig = Rig::new(&air, &clouds, DVec3::Y, DVec3::ZERO);
        let input = [0.0, 15_000.0].map(|h| rig.render(DVec3::Y * h).extend(0.0).to_array());
        let out = rig.probe("returned", &input, Vec3::Y, 0.0, 0);
        assert_eq!(out[0], [0.0; 4]);
        let added = luminance(&out[1]) * std::f64::consts::TAU;
        if white {
            assert!(added.abs() < 0.001, "extra reflected flux {added}");
        } else {
            assert!((0.25..=1.0).contains(&added), "reflected flux {added}");
        }
    }
    assert_clean();
}

/// Near a cloud top seen from orbit, the nearest shadow texel can span the whole cloud.
#[test]
fn sunlight_on_distant_clouds_matches_a_fine_march() {
    let to_sun = dir(25.0, 30.0);
    let rig = Rig::new(&airless(), &Clouds::default(), to_sun, DVec3::Y * 400_000.0);
    let n = 8192;
    let input: Vec<_> = (0..n)
        .map(|i| {
            let up = spiral(i, 0.99 + 0.008 * f64::from(i) / f64::from(n));
            let height = 1_000.0 + f64::from(i % 8) * 350.0;
            rig.render(up * (RADIUS + height) - DVec3::Y * RADIUS)
                .extend(0.0)
                .to_array()
        })
        .collect();
    let out = rig.probe("shadow", &input, to_sun.as_vec3(), 0.0, 0);
    let error = out
        .iter()
        .map(|p| f64::from(((-p[0]).exp() - (-p[1]).exp()).abs()))
        .sum::<f64>()
        / out.len() as f64;
    assert!(error < 0.08, "mean error in sun transmittance {error:.3}");
    assert_clean();
}

/// From above the clouds, sunlight grazing the planet crosses the ice on both sides of the limb.
#[test]
fn twilight_is_shaded_above_the_shell() {
    let clouds = Clouds {
        cover: -30.0,
        ice: 1.0,
        ..Clouds::default()
    };
    let eye = DVec3::Y * 15_000.0;
    let tangent = RADIUS + 9_500.0;
    let elevation = -(tangent / (RADIUS + eye.y)).acos().to_degrees();
    let sun = dir(elevation, 0.0);
    let rig = Rig::new(&airless(), &clouds, sun, eye);
    let input = [rig.render(eye).extend(0.0).to_array()];
    let [toward, marched, ..] = rig.probe("shadow", &input, sun.as_vec3(), 0.0, 0)[0];
    assert!(marched > 1.0 && ((-toward).exp() - (-marched).exp()).abs() < 0.01);
    assert_clean();
}

/// The columns the sun shadow maps hold against marches up them, near a focus among the clouds: a
/// low sun sees a column's top far from the point it is looked up for.
#[test]
fn shadow_maps_hold_the_column_over_a_point() {
    for elevation in [55.0, 25.0] {
        let to_sun = dir(elevation, 30.0);
        let focus = DVec3::Y * 5_000.0;
        let rig = Rig::new(&airless(), &Clouds::default(), to_sun, focus);
        let n = 64;
        let input: Vec<[f32; 4]> = (0..n * n)
            .map(|i| {
                let [x, z] = [i % n, i / n].map(|k| (f64::from(k) - 31.5) * 157.3);
                let altitude = 1_000.0 + f64::from(i % 7) * 600.0;
                let up = DVec3::new(x, RADIUS, z).normalize();
                rig.render(up * (RADIUS + altitude) - DVec3::Y * RADIUS)
                    .extend(0.0)
                    .to_array()
            })
            .collect();
        let out = rig.probe("shadow", &input, to_sun.as_vec3(), 0.0, 0);
        let light = |depth: f32| f64::from((-depth).exp());
        let error = out
            .iter()
            .map(|c| (light(c[2]) - light(c[3])).abs())
            .sum::<f64>()
            / out.len() as f64;
        assert!(
            error < 0.03,
            "sun at {elevation}: light through the maps' columns is {error:.3} from the marched on \
             average"
        );
    }
    assert_clean();
}

/// The flights and shadow rays of the renderer's reference paths through clouds and air pass a distance
/// as often as light does, from points under, in and over the clouds, and scatter by sound densities.
#[test]
fn reference_flights_follow_the_transmittance() {
    let to_sun = dir(30.0, 0.0);
    let clouds = Clouds {
        cover: 1.5,
        ..Clouds::default()
    };
    let rig = Rig::new(&earth(), &clouds, to_sun, DVec3::ZERO);
    let lengths = [30.0, 300.0, 3_000.0, 30_000.0];
    let input: Vec<[f32; 4]> = (0..4096)
        .map(|i| {
            let x = f64::from(i % 64) * 1_237.3 - 40_000.0;
            let z = f64::from(i / 64) * 1_191.7 - 40_000.0;
            let up = DVec3::new(x, RADIUS, z).normalize();
            let altitude = 5.0 + 1_000.0 * f64::from(i % 5);
            rig.render(up * (RADIUS + altitude) - DVec3::Y * RADIUS)
                .extend(lengths[i as usize / 5 % 4])
                .to_array()
        })
        .collect();
    let draws = 128;
    let mut sums = [[0.0; 3]; 4];
    for batch in 0..draws {
        let out = rig.probe("flights", &input, to_sun.as_vec3(), 0.0, batch);
        for (i, [passed, lit, share, weight]) in out.into_iter().enumerate() {
            assert!(
                (0.0..2.0).contains(&weight),
                "ray {i} over {} m: weight {weight}",
                input[i][3]
            );
            for (s, v) in sums[i / 5 % 4].iter_mut().zip([passed, lit, share]) {
                *s += f64::from(v);
            }
        }
    }
    for (length, s) in lengths.iter().zip(sums) {
        // The first batch alone marches for the share.
        let rays = input.len() as f64 / 4.0;
        let [passed, lit] = [s[0], s[1]].map(|s| s / (f64::from(draws) * rays));
        let share = s[2] / rays;
        assert!(
            (passed - share).abs() < 0.005 && (lit - share).abs() < 0.005,
            "over {length} m {passed:.4} of the flights pass, {lit:.4} of the shadow rays and \
             {share:.4} of the light"
        );
    }
    assert_clean();
}

/// Texels across the tests' ground, and its width, m.
const MAP: u32 = 1024;
const WIDTH: f64 = 320_000.0;

/// Heights at the middles of a map's texels from their distances east and south of its middle, m.
fn relief(height: impl Fn(DVec2) -> f64) -> Vec<f32> {
    let n = MAP as usize;
    (0..n * n)
        .map(|i| {
            let at = [i % n, i / n].map(|c| ((c as f64 + 0.5) / n as f64 - 0.5) * WIDTH);
            height(at.into()) as f32
        })
        .collect()
}

fn ground(heights: &[f32]) -> Ground<'_> {
    Ground {
        up: Vec3::Y,
        across: Vec3::X,
        width: WIDTH as f32,
        roughness: 0.5,
        size: MAP,
        heights,
    }
}

/// The zenith over the map's point `at`, with `altitude`.
fn over(at: DVec2, altitude: f64) -> [f32; 4] {
    let up = DVec3::new(at.x, RADIUS, at.y).normalize();
    up.as_vec3().extend(altitude as f32).to_array()
}

/// Range upon range of mountains, m.
fn ranges(at: DVec2) -> f64 {
    let ridge = |east: f64, south: f64, height: f64, width: f64, length: f64| {
        let d = at - DVec2::new(east, south);
        height * (-(d.x / width).powi(2) - (d.y / length).powi(2)).exp()
    };
    ridge(-20_000.0, 0.0, 2600.0, 9000.0, 50_000.0)
        + ridge(15_000.0, 20_000.0, 1900.0, 6000.0, 25_000.0)
        + ridge(-60_000.0, -40_000.0, 3100.0, 12_000.0, 18_000.0)
}

/// How far linear theory has a steady wind of `speed` m/s raise the dry standard atmosphere `altitude`
/// m over a low ridge, whose profile is `height`, at `x` m past its crest: each of the ridge's waves
/// solves Scorer's equation up from the ground, and above the tropopause carries its energy away.
fn linear_rise(height: impl Fn(f64) -> f64, speed: f64, altitude: f64, x: &[f64]) -> Vec<f64> {
    const LENGTH: f64 = 640_000.0;
    const TROPOPAUSE: f64 = 11_000.0;
    let mul = |a: DVec2, b: DVec2| DVec2::new(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
    let squared = |z: f64| {
        let t = 288.15 - 0.0065 * z.min(TROPOPAUSE);
        let lapse = if z < TROPOPAUSE { 0.0065 } else { 0.0 };
        9.81 / t * (0.00976 - lapse) / speed.powi(2) - 1.0 / (4.0 * 9000f64.powi(2))
    };
    let samples = 4096;
    let mut rise = vec![0.0; x.len()];
    for n in 1..400 {
        let k = std::f64::consts::TAU * f64::from(n) / LENGTH;
        let mut wave = DVec2::ZERO;
        for i in 0..samples {
            let s = (f64::from(i) / f64::from(samples) - 0.5) * LENGTH;
            let (sin, cos) = (k * s).sin_cos();
            wave += height(s) * DVec2::new(cos, -sin) / f64::from(samples);
        }
        let above = squared(TROPOPAUSE) - k * k;
        // The wind blows toward +x, so waves that lean upwind with height carry energy up.
        let mut v = DVec2::X;
        let mut slope = if above > 0.0 {
            DVec2::new(0.0, above.sqrt())
        } else {
            DVec2::new(-(-above).sqrt(), 0.0)
        };
        let steps = 2200;
        let dz = TROPOPAUSE / f64::from(steps);
        let at = (altitude / dz).round() as i32;
        let mut there = v;
        for i in (0..steps).rev() {
            slope += (squared((f64::from(i) + 0.5) * dz) - k * k) * v * dz;
            v -= slope * dz;
            if i == at {
                there = v;
            }
        }
        let share = mul(there, DVec2::new(v.x, -v.y)) / v.length_squared();
        let grown = 2.0 * (altitude / 18_000.0).exp() * mul(wave, share);
        for (r, x) in rise.iter_mut().zip(x) {
            let (sin, cos) = (k * x).sin_cos();
            *r += grown.x * cos - grown.y * sin;
        }
    }
    rise
}

/// Wind over a low ridge rises and sinks as linear theory has it, waves aloft included.
#[test]
fn air_over_a_low_ridge_follows_linear_theory() {
    let profile = |x: f64| 150.0 / (1.0 + (x / 8000.0).powi(2));
    let heights = relief(|at| profile(at.x));
    let clouds = Clouds {
        cover: -30.0,
        // No turn of the planet about the map's zenith.
        pole: Vec3::Z,
        wind: Wind::over(Vec3::Y, Vec3::X * 15.0, Vec3::X * 15.0),
        ..Clouds::default()
    };
    let ground = Ground {
        // As smooth as the water the wind comes over, whose drag it is in balance with.
        roughness: 2e-4,
        ..ground(&heights)
    };
    let rig = Rig::over(&airless(), &clouds, DVec3::Y, &ground, &[7200.0]);
    let x: Vec<f64> = (-30..=50).map(|i| f64::from(i) * 1000.0).collect();
    for altitude in [500.0, 1500.0, 3000.0, 6000.0, 9000.0] {
        let input: Vec<[f32; 4]> = x
            .iter()
            .map(|&x| over(DVec2::new(x, 0.0), altitude))
            .collect();
        let out = rig.probe("relief", &input, Vec3::ZERO, 0.0, 0);
        let want = linear_rise(profile, 15.0, altitude, &x);
        let sum = |f: &dyn Fn(usize) -> f64| (0..x.len()).map(f).sum::<f64>();
        let got = |i: usize| f64::from(out[i][0]);
        let apart = (sum(&|i| (got(i) - want[i]).powi(2)) / sum(&|i| want[i].powi(2))).sqrt();
        // Interpolation takes some of a wave's strength on its way up.
        let most = if altitude < 1000.0 { 0.1 } else { 0.5 };
        assert!(
            apart < most,
            "{altitude} m up, the air's rise is {apart:.3} of itself off"
        );
    }
    assert_clean();
}

/// Air from the store of an earlier run is the same air, at the clock it was kept for and at others.
#[test]
fn kept_air_goes_on_as_it_was() {
    let heights = relief(ranges);
    let clouds = Clouds {
        wind: Wind::over(Vec3::Y, Vec3::X * 14.0, Vec3::new(35.0, 0.0, 10.0)),
        ..Clouds::default()
    };
    let dir = test_util::dirs::scratch().join("air");
    let _ = std::fs::remove_dir_all(&dir);
    let input: Vec<[f32; 4]> = (0..100_000)
        .map(|i| {
            let at = DVec2::new(f64::from(i % 316), f64::from(i / 316)) * 900.0 - 142_000.0;
            over(at, f64::from(i % 64) / 64.0 * 12_000.0)
        })
        .collect();
    let air = |clocks: &[f64]| {
        let ground = ground(&heights);
        let rig = Rig::kept(&airless(), &clouds, DVec3::Y, &ground, Some(&dir), clocks);
        rig.probe("relief", &input, Vec3::ZERO, 0.0, 0)
    };
    let files = || {
        let mut files: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        files.sort();
        files
    };
    let made = air(&[5.0, 45.0]);
    let kept = files();
    assert_eq!(kept.len(), 1);
    let long_ago = std::time::SystemTime::UNIX_EPOCH;
    let file = std::fs::File::options().write(true).open(&kept[0]).unwrap();
    file.set_modified(long_ago).unwrap();
    drop(file);
    let loaded = air(&[45.0]);
    assert_eq!(files(), kept);
    let used = std::fs::metadata(&kept[0]).unwrap().modified().unwrap();
    assert!(used > long_ago, "the air ran again");
    assert!(made == loaded, "the kept air goes on otherwise");
    assert!(
        made.iter().any(|m| m[0].abs() > 100.0),
        "the air stands still"
    );
    let unrelated = dir.join("forecast.air");
    std::fs::write(&unrelated, "forecast").unwrap();
    orr_atmosphere::trim_air_store(&dir, std::time::Duration::ZERO, 0).unwrap();
    assert_eq!(files(), [unrelated]);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_clean();
}

/// Air that already flows takes a new wind up from there, where air from rest would have settled in it.
#[test]
fn air_flows_on_into_new_weather() {
    let heights = relief(ranges);
    let ground = ground(&heights);
    let blowing = |speed: f32| Clouds {
        wind: Wind::over(Vec3::Y, Vec3::X * speed, Vec3::X * speed),
        ..Clouds::default()
    };
    let input: Vec<[f32; 4]> = (0..10_000)
        .map(|i| {
            let at = DVec2::new(f64::from(i % 100), f64::from(i / 100)) * 2000.0 - 99_000.0;
            over(at, 3500.0)
        })
        .collect();
    let risen = |frames: &[(f64, Clouds)]| -> Vec<f64> {
        let rig = Rig::with(&Setup {
            atmosphere: &airless(),
            lights: &[solar_disc(Vec3::Y)],
            focus: DVec3::ZERO,
            ground: Some((&ground, None)),
            frames,
        });
        let out = rig.probe("relief", &input, Vec3::ZERO, 0.0, 0);
        out.iter().map(|o| o[0].into()).collect()
    };
    let before = risen(&[(5.0, blowing(14.0))]);
    let changed = risen(&[(5.0, blowing(14.0)), (15.0, blowing(-14.0))]);
    let settled = risen(&[(15.0, blowing(-14.0))]);
    let apart = |a: &[f64], b: &[f64]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let (step, whole) = (apart(&changed, &before), apart(&settled, &before));
    assert!(
        whole > 0.0 && step < 0.2 * whole,
        "a step after the wind turned the air had gone {:.2} of the way",
        step / whole
    );
    assert_clean();
}

/// The shadow maps are the brightest light's, whichever light the sky lists first.
#[test]
fn the_brightest_light_has_the_shadow_maps() {
    let heights = relief(ranges);
    let ground = ground(&heights);
    let sun = solar_disc(dir(3.0, 10.0).as_vec3());
    let moon = DirectionalLight {
        illuminance: sun.illuminance * 1e-5,
        ..solar_disc(dir(50.0, 200.0).as_vec3())
    };
    let input: Vec<[f32; 4]> = (0..10_000)
        .map(|i| {
            let at = DVec2::new(f64::from(i % 100), f64::from(i / 100)) * 1400.0 - 70_000.0;
            over(at, ranges(at) + 200.0)
        })
        .collect();
    let shades = |lights: &[DirectionalLight]| -> Vec<f32> {
        let rig = Rig::with(&Setup {
            atmosphere: &airless(),
            lights,
            focus: DVec3::ZERO,
            ground: Some((&ground, None)),
            frames: &[(0.0, Clouds::default())],
        });
        let out = rig.probe("relief", &input, Vec3::ZERO, 0.0, 0);
        out.iter().map(|o| o[2]).collect()
    };
    let alone = shades(&[sun]);
    assert!(alone.iter().any(|&s| s < 0.1) && alone.iter().any(|&s| s > 0.9));
    assert!(shades(&[moon, sun]) == alone, "the moon has the maps");
    // The sun that has set at the focus still lights clouds toward it, and one far under does not.
    let moonlit = shades(&[moon]);
    let set = |elevation| solar_disc(dir(elevation, 10.0).as_vec3());
    assert!(
        shades(&[moon, set(-4.0)]) != moonlit,
        "the moon has the maps at dusk"
    );
    assert!(
        shades(&[set(-12.0), moon]) == moonlit,
        "the sun has the maps at night"
    );
    assert_clean();
}

/// The ground's shadow maps against rays toward the sun through the heights they are made from.
#[test]
fn mountains_shade_the_clouds_and_the_air() {
    let heights = relief(ranges);
    for (elevation, azimuth) in [(3.0, 10.0), (3.0, 200.0)] {
        let to_sun = dir(elevation, azimuth);
        let ground = ground(&heights);
        let rig = Rig::over(&airless(), &Clouds::default(), to_sun, &ground, &[0.0]);
        let points: Vec<(DVec2, f64)> = (0..20_000)
            .map(|i| {
                let at = DVec2::new(f64::from(i % 200), f64::from(i / 200) * 2.0) * 700.0;
                (at - 70_000.0, 100.0 + f64::from(i * 7 % 23) * 160.0)
            })
            .filter(|&(at, altitude)| altitude > ranges(at) + 100.0)
            .collect();
        let input: Vec<[f32; 4]> = points.iter().map(|&(at, z)| over(at, z)).collect();
        let out = rig.probe("relief", &input, Vec3::ZERO, 0.0, 0);
        // The edge a map gives a shadow here is this wide, m.
        let texel = 600.0;
        let open = |at: DVec2, altitude: f64| {
            let p = DVec3::new(at.x, RADIUS, at.y).normalize() * (RADIUS + altitude);
            (1..1500).all(|i| {
                let q = p + to_sun * f64::from(i) * 100.0;
                let on = DVec2::new(q.x, q.z) * RADIUS / q.y;
                on.abs().max_element() > WIDTH / 2.0 || q.length() - RADIUS > ranges(on)
            })
        };
        let near = [DVec3::X, DVec3::Y, DVec3::Z].map(|d| d * texel);
        let mut seen = [0.0; 2];
        let mut off = [0.0; 2];
        for (&(at, altitude), o) in points.iter().zip(&out) {
            let lit = open(at, altitude);
            let sure = near
                .iter()
                .flat_map(|d| [*d, -*d])
                .all(|d| open(at + DVec2::new(d.x, d.y), altitude + d.z) == lit);
            if sure {
                seen[usize::from(lit)] += 1.0;
                off[usize::from(lit)] += (f64::from(o[2]) - f64::from(lit)).abs();
            }
        }
        let [dark, bright] = [off[0] / seen[0], off[1] / seen[1]];
        assert!(
            seen[0] > 20.0 && dark < 0.05 && bright < 1e-3,
            "sun at {elevation}: {dark:.3} of the light in {} shadows, {bright:.5} missing out of them",
            seen[0]
        );
    }
    assert_clean();
}
