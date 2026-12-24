//! The clouds as real time marches them against the path-traced reference, and the parts the march
//! reads against marches of their own.

use clouds_suite::{Rig, airless, dir, earth};
use orr_clouds::{Clouds, Wind};
use orr_math::{DMat3, DVec3, Vec3};
use orr_scene::testing::assert_clean;

const RADIUS: f64 = 6_360_000.0;
/// Rays along one side of a view's square.
const SIDE: usize = 24;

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

#[test]
fn the_march_agrees_with_the_path_traced_reference() {
    let eye = DVec3::new(0.0, 400_000.0, 0.0);
    let mut report = Vec::new();
    // The last is the largest relative error of a quarter view's mean. The slab tables hold sheets
    // exactly; the light in broken cloud they approximate, over a wider noise of the reference.
    for (cover, elevation, view, tolerance) in [
        // Overcast: slabs as flat as the slab tables' own.
        (30.0, 60.0, -90.0, 0.1),
        (30.0, 20.0, -90.0, 0.1),
        (1.5, 60.0, -90.0, 0.2),
        (0.0, 60.0, -90.0, 0.25),
        (1.5, 20.0, -90.0, 0.2),
        (0.0, 20.0, -90.0, 0.25),
        (1.5, 40.0, -35.0, 0.2),
    ] {
        let clouds = Clouds {
            cover,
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
                "cover {cover}, sun at {elevation}, view at {view}: \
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
        println!("LIT {eye} {cover} {sun} {view}: {:.5}", some / all);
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
            let turn = f64::from(i) * std::f64::consts::PI * (3.0 - 5f64.sqrt());
            let s = (1.0 - z * z).sqrt();
            let up = DVec3::new(s * turn.cos(), z, s * turn.sin()).as_vec3();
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

/// Clouds as wide as the noise's finer scales are gone within the hour, those as wide as its coarsest are
/// not.
#[test]
fn small_clouds_live_shorter_than_wide_ones() {
    let read = |clock, width| {
        let n = 40_000;
        let input: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let z = 1.0 - (2.0 * f64::from(i) + 1.0) / f64::from(n);
                let a = f64::from(i) * std::f64::consts::PI * (3.0 - 5f64.sqrt());
                let s = (1.0 - z * z).sqrt();
                let up = DVec3::new(s * a.cos(), z, s * a.sin());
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
                    let a = f64::from(i) * std::f64::consts::PI * (3.0 - 5f64.sqrt());
                    let s = (1.0 - z * z).sqrt();
                    let up = turned * DVec3::new(s * a.cos(), z, s * a.sin());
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
                let turn = f64::from(i) * std::f64::consts::PI * (3.0 - 5f64.sqrt());
                let s = (1.0 - z * z).sqrt();
                let up = DVec3::new(s * turn.cos(), z, s * turn.sin()).as_vec3();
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

/// The flights of the renderer's reference paths through clouds and air pass a distance as often as
/// light does, from points under, in and over the clouds, and scatter by sound densities.
#[test]
fn reference_flights_follow_the_transmittance() {
    let to_sun = dir(30.0, 0.0);
    let clouds = Clouds {
        cover: 1.5,
        ..Clouds::default()
    };
    let rig = Rig::exact(&earth(), &clouds, to_sun);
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
    let draws = 32;
    let mut sums = [[0.0; 2]; 4];
    for batch in 0..draws {
        let out = rig.probe("flights", &input, to_sun.as_vec3(), 0.0, batch);
        for (i, [passed, share, light, weight]) in out.into_iter().enumerate() {
            assert!(
                light.is_finite() && light >= 0.0 && (0.0..2.0).contains(&weight),
                "ray {i} over {} m: light {light}, weight {weight}",
                input[i][3]
            );
            let s = &mut sums[i / 5 % 4];
            s[0] += f64::from(passed);
            s[1] += f64::from(share);
        }
    }
    for (length, [passed, share]) in lengths.iter().zip(sums) {
        let n = f64::from(draws) * input.len() as f64 / 4.0;
        assert!(
            (passed - share).abs() / n < 0.01,
            "over {length} m {:.4} of the flights pass, {:.4} of the light",
            passed / n,
            share / n
        );
    }
    assert_clean();
}
