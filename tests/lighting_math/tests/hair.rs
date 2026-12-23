//! orr_lighting's hair BSDF against a dielectric cylinder traced ray by ray, and its energy,
//! sampling and tilt against their closed forms; orr_scene's rays at strands against a march.

use std::f64::consts::PI;

use lighting_math::{Strand, finite_non_negative, swept_intersect};
use openpbr_ref::walk::fresnel;
use orr_math::{DVec3, Vec3};
use orr_pack::material::Hair;
use shader_math::stats::{Rng, SphereGrid, chi_square_p};

const N: [f32; 3] = [1.0, 0.0, 0.0];
const T: [f32; 3] = [0.0, 0.0, 1.0];

/// Hair of no tint, no tilt and no color of its own, every lobe of variance `v` and scale `s`.
fn hair(v: f32, s: f32) -> Hair {
    Hair {
        tint_r: [1.0; 3],
        ior: 1.55,
        tint_tt: [1.0; 3],
        tilt: 0.0,
        tint_trt: [1.0; 3],
        absorption: 1.0,
        roughness_r: [v, s],
        roughness_tt: [v, s],
        roughness_trt: [v, s],
    }
}

/// `h` with the light of lobe `lobe` alone, TRT with what stays in longer.
fn lobe_of(h: Hair, lobe: usize) -> Hair {
    let tint = |k| if k == lobe { [1.0; 3] } else { [0.0; 3] };
    Hair {
        tint_r: tint(0),
        tint_tt: tint(1),
        tint_trt: tint(2),
        ..h
    }
}

/// The unit direction at `theta` from the plane across the strand and `phi` around it from its
/// normal.
fn direction(theta: f64, phi: f64) -> DVec3 {
    let across = theta.cos();
    DVec3::new(across * phi.cos(), across * phi.sin(), theta.sin())
}

/// The rays of light that leave a smooth cylinder of radius 1 about z, of IOR `ior` and absorbing
/// `sigma`, along the ray that meets it at `N` from `view`: each one's direction and share.
fn traced(view: DVec3, ior: f64, sigma: f64, count: usize) -> Vec<(DVec3, f64)> {
    let mut p = DVec3::X;
    let mut out = Vec::new();
    let ci = view.dot(p);
    let into = -view / ior;
    let ct = (1.0 - (1.0 - ci * ci) / (ior * ior)).sqrt();
    let mut d = into + (ci / ior - ct) * p;
    let f = fresnel(ior, ci);
    out.push((2.0 * ci * p - view, f));
    let mut left = 1.0 - f;
    while out.len() < count {
        // To the far wall: |p + t d| = 1 across the axis.
        let (q, e) = (p.truncate(), d.truncate());
        let t = -2.0 * q.dot(e) / e.dot(e);
        left *= (-sigma * t).exp();
        p += t * d;
        p.z = 0.0;
        let c = d.dot(p);
        let beyond = 1.0 - ior * ior * (1.0 - c * c);
        assert!(beyond > 0.0, "a ray that came in goes out");
        let co = beyond.sqrt();
        let f = fresnel(1.0 / ior, c);
        out.push((ior * d + (co - ior * c) * p, left * (1.0 - f)));
        left *= f;
        d -= 2.0 * c * p;
    }
    out
}

#[test]
fn a_smooth_strand_scatters_as_a_traced_cylinder() {
    let sigma = [0.1f64, 0.4, 1.5];
    let color = sigma.map(|s| (-s.sqrt()).exp() as f32);
    let smooth = hair(1e-3, 1e-3);
    for theta in [0.0, 0.5, -1.2] {
        for h in [0.0, 0.3, -0.8, 0.97f64] {
            let view = direction(theta, h.asin());
            let rays = sigma.map(|s| traced(view, 1.55, s, 40));
            for lobe in 0..3 {
                let strand =
                    Strand::new(&lobe_of(smooth, lobe), color, N, T, view.as_vec3().into());
                let albedo = strand.albedo();
                for c in 0..3 {
                    let share: f64 = match lobe {
                        2 => rays[c][2..].iter().map(|r| r.1).sum(),
                        k => rays[c][k].1,
                    };
                    let got = f64::from(albedo[c]);
                    assert!(
                        (got - share).abs() < 1e-5 + 1e-4 * share,
                        "theta {theta} h {h} lobe {lobe}: returns {got}, a cylinder {share}"
                    );
                }
                // The mean of the drawn directions, which the even last lobe leaves around the
                // strand where TRT has it.
                // The first number says which lobe and where around the strand.
                let (around, along) = (1024, 12);
                let mut mean = DVec3::ZERO;
                for i in 0..around * along * along {
                    let u = [
                        (i / (along * along)) as f32 / around as f32,
                        (i / along % along) as f32 / along as f32,
                        (i % along) as f32 / along as f32,
                    ];
                    let u = [
                        u[0] + 0.5 / around as f32,
                        u[1] + 0.5 / along as f32,
                        u[2] + 0.5 / along as f32,
                    ];
                    mean += DVec3::from(strand.sample(u).wi.map(f64::from));
                }
                mean /= f64::from(around * along * along);
                let exact = rays[0][lobe].0;
                assert!(
                    (mean.z - exact.z).abs() < 5e-3,
                    "theta {theta} h {h} lobe {lobe}: along {} for {}",
                    mean.z,
                    exact.z
                );
                let turn = mean.truncate().angle_to(exact.truncate());
                assert!(
                    turn.abs() < 5e-3,
                    "theta {theta} h {h} lobe {lobe}: around by {turn} of {exact}"
                );
            }
        }
    }
}

#[test]
fn a_strand_that_absorbs_nothing_returns_all_its_light() {
    let grid = SphereGrid {
        nz: 1500,
        nphi: 3000,
    };
    let turned = |v, s, tilt| Hair { tilt, ..hair(v, s) };
    let cases = [
        (hair(1e-3, 1e-2), 0.0, 0.0),
        (hair(0.02, 0.05), 0.6, -0.5),
        (hair(0.3, 0.2), -1.0, 0.9),
        (hair(1.0, 0.63), 1.4, 0.2),
        (turned(0.05, 0.1, 0.05), 0.3, 0.6),
        (turned(0.05, 0.1, -0.05), 1.55, -0.9),
    ];
    std::thread::scope(|s| {
        for (hair, theta, h) in &cases {
            let grid = &grid;
            s.spawn(move || {
                let view = direction(*theta, f64::asin(*h)).as_vec3().into();
                let strand = Strand::new(hair, [1.0; 3], N, T, view);
                for (what, sum) in [
                    (
                        "light",
                        grid.integrate(1, |d| f64::from(strand.eval(d).0[1])),
                    ),
                    (
                        "density",
                        grid.integrate(1, |d| f64::from(strand.density(d))),
                    ),
                ] {
                    let sum: f64 = sum.iter().sum();
                    assert!(
                        (sum - 1.0).abs() < 2e-3,
                        "{hair:?} theta {theta} h {h}: {what} {sum}"
                    );
                }
            });
        }
    });
}

#[test]
fn a_strands_scales_tilt_each_lobe_by_its_own_multiple() {
    let (theta, tilt) = (0.4f64, 0.06f64);
    let view = direction(theta, 0.3).as_vec3().into();
    for (lobe, times) in [2.0, -1.0, -4.0].into_iter().enumerate() {
        let tilted = Hair {
            tilt: tilt as f32,
            ..lobe_of(hair(1e-3, 0.1), lobe)
        };
        let strand = Strand::new(&tilted, [0.5; 3], N, T, view);
        let mut sum = 0.0;
        let mut count = 0.0;
        let mut rng = Rng::new(7);
        for _ in 0..40_000 {
            let s = strand.sample([rng.f32(), rng.f32(), rng.f32()]);
            // Only the lobe itself tilts, not what stays in longer.
            if s.lobe as usize == lobe {
                sum += f64::from(s.wi[2]).asin();
                count += 1.0;
            }
        }
        let angle = -(theta + times * tilt);
        assert!(
            (sum / count - angle).abs() < 2e-3,
            "lobe {lobe}: {} for {angle}",
            sum / count
        );
    }
}

#[test]
fn directions_are_drawn_with_their_density() {
    let grid = SphereGrid { nz: 24, nphi: 32 };
    let samples = 200_000;
    let painted = Hair {
        tilt: -0.05,
        roughness_r: [0.05, 0.12],
        roughness_tt: [0.0125, 0.12],
        roughness_trt: [0.2, 0.12],
        tint_tt: [0.9, 0.5, 0.1],
        ..hair(0.0, 0.0)
    };
    for (hair, theta, h) in [
        (hair(0.02, 0.05), 0.5, 0.4),
        (painted, -0.9, -0.7),
        (hair(1.0, 0.6), 0.1, 0.95),
    ] {
        let view = direction(theta, f64::asin(h)).as_vec3().into();
        let strand = Strand::new(&hair, [0.7, 0.45, 0.2], N, T, view);
        let expected: Vec<f64> = grid
            .integrate(24, |d| f64::from(strand.density(d)))
            .iter()
            .map(|p| p * f64::from(samples))
            .collect();
        let mut observed = vec![0.0; grid.cells()];
        let mut sum = [0.0; 3];
        let mut rng = Rng::new(11);
        for _ in 0..samples {
            let s = strand.sample([rng.f32(), rng.f32(), rng.f32()]);
            assert!(s.pdf > 0.0, "{hair:?} draws a direction");
            assert!((s.pdf - strand.density(s.wi)).abs() <= 1e-4 * s.pdf);
            observed[grid.cell(s.wi)] += 1.0;
            for (sum, w) in sum.iter_mut().zip(s.weight) {
                *sum += f64::from(w) / f64::from(samples);
            }
        }
        let p = chi_square_p(&observed, &expected);
        assert!(p > 1e-3, "{hair:?}: p {p}");
        for (got, want) in sum.iter().zip(strand.albedo()) {
            assert!(
                (got - f64::from(want)).abs() < 5e-3,
                "{hair:?}: {got} for {want}"
            );
        }
    }
}

#[test]
fn a_strand_seen_and_lit_along_itself_stays_finite() {
    let mut rng = Rng::new(3);
    let ends = [0.5 * PI, -0.5 * PI, 0.5 * PI - 1e-4];
    for v in [1e-3, 1.0] {
        for theta in ends {
            let view = direction(theta, 0.7).as_vec3().into();
            let strand = Strand::new(&hair(v, 1e-3), [0.0, 0.5, 1.0], N, T, view);
            let along = ends.map(|theta| direction(theta, 2.0).as_vec3().into());
            let drawn = (0..61).map(|_| strand.sample([rng.f32(), rng.f32(), rng.f32()]).wi);
            for wi in along.into_iter().chain(drawn) {
                let (value, pdf) = strand.eval(wi);
                assert!(
                    pdf.is_finite() && finite_non_negative(value),
                    "v {v} theta {theta} toward {wi:?}: {value:?} at {pdf}"
                );
            }
        }
    }
}

/// The distance from `p` to the sphere of radii `ra` to `rb` swept from `a` to `b`, and the normal
/// there.
fn swept_distance(p: DVec3, [a, b]: [DVec3; 2], [ra, rb]: [f64; 2]) -> (f64, DVec3) {
    let from = |u: f64| p - a.lerp(b, u);
    let distance = |u: f64| from(u).length() - (ra + u * (rb - ra));
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..80 {
        let third = (hi - lo) / 3.0;
        if distance(lo + third) < distance(hi - third) {
            hi -= third;
        } else {
            lo += third;
        }
    }
    let u = 0.5 * (lo + hi);
    (distance(u), from(u).normalize())
}

#[test]
fn a_ray_from_afar_meets_a_hair_where_a_march_does() {
    let mut rng = Rng::new(9);
    let (mut hits, mut misses) = (0, 0);
    for _ in 0..4000 {
        // Radii of 0.02 to 0.08 mm on segments of 1 mm to 10 cm, seen from 0.5 to 4 m, by rays at up
        // to 1.5 radii from the axis.
        let [ra, rb] = [(); 2].map(|()| 2e-5 * 4f32.powf(rng.f32()));
        let along = Vec3::from(rng.unit());
        let a = Vec3::from(rng.unit()) * 0.5 * 8f32.powf(rng.f32());
        let b = a + along * 1e-3 * 100f32.powf(rng.f32());
        let u = rng.f32();
        let axis = a.lerp(b, u).as_dvec3();
        let aside = axis.cross(along.as_dvec3()).normalize() * f64::from(rng.range(-1.5, 1.5));
        let toward = axis + aside * f64::from(ra + u * (rb - ra));
        let d = toward.normalize().as_vec3().normalize();
        let hit = swept_intersect(d.to_array(), a.to_array(), b.to_array(), ra, rb);

        let ray = d.as_dvec3().normalize();
        let (ends, radii) = ([a, b].map(Vec3::as_dvec3), [ra, rb].map(f64::from));
        let (mut t, mut nearest) = (axis.length() - 0.2, f64::MAX);
        let mut normal = None;
        while normal.is_none() && t < axis.length() + 0.2 {
            let (distance, n) = swept_distance(ray * t, ends, radii);
            normal = (distance < 1e-9).then_some(n);
            nearest = nearest.min(distance);
            t += distance;
        }
        // How far the ray rounds to the side.
        let slip = 2.0 * f64::from(f32::EPSILON) * axis.length();
        match (normal, hit) {
            (Some(normal), hit) if -normal.dot(ray) > 0.3 => {
                let (at, n) = hit.unwrap_or_else(|| panic!("missed {a} to {b} along {d}"));
                let off = (DVec3::from(n.map(f64::from)) - normal).length();
                let bent = slip / radii[0].min(radii[1]) / 0.3 + 1e-3;
                assert!(
                    off < bent,
                    "normal {n:?} for {normal} from {a} to {b} along {d}"
                );
                let off = (f64::from(at) - t).abs();
                assert!(
                    off < slip / 0.3 + 1e-6,
                    "{at} m for {t} m from {a} to {b} along {d}"
                );
                hits += 1;
            }
            (None, hit) if nearest > slip => {
                assert!(hit.is_none(), "met {a} to {b} along {d}, {nearest} m off");
                misses += 1;
            }
            _ => {}
        }
    }
    assert!(hits > 2000 && misses > 1000, "{hits} hits, {misses} misses");
}
