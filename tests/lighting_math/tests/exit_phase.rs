//! orr_lighting's `transmitted_phase` against the Henyey-Greenstein phase function integrated over
//! the hemisphere it leaves through.

use std::f64::consts::PI;

use lighting_math::transmitted_phase;

/// Unpolarized Fresnel transmission from inside a dielectric of `ior`, at cosine `c`.
fn transmission(ior: f64, c: f64) -> f64 {
    let sine2 = ior * ior * (1.0 - c * c);
    if sine2 >= 1.0 {
        return 0.0;
    }
    let t = (1.0 - sine2).sqrt();
    let s = (ior * c - t) / (ior * c + t);
    let p = (c - ior * t) / (c + ior * t);
    1.0 - 0.5 * (s * s + p * p)
}

/// The integral by the midpoint rule over the way out's angle to the normal, up to the critical
/// angle, and its azimuth.
fn integral(g: f64, into: f64, ior: f64) -> f64 {
    let (steps, turns) = (400, 300);
    let sine_into = (1.0 - into * into).max(0.0).sqrt();
    let end = (1.0 / ior).asin();
    let mut sum = 0.0;
    for i in 0..steps {
        let (sine, c) = ((f64::from(i) + 0.5) / f64::from(steps) * end).sin_cos();
        let ring: f64 = (0..turns)
            .map(|k| {
                let turn = PI * (f64::from(k) + 0.5) / f64::from(turns);
                let cos = into * c + sine_into * sine * turn.cos();
                let apart = 1.0 + g * g - 2.0 * g * cos;
                1.0 / (apart * apart.sqrt())
            })
            .sum();
        sum += ring * transmission(ior, c) * c * sine;
    }
    sum * (1.0 - g * g) / (4.0 * PI) * 2.0 * PI / f64::from(turns) * end / f64::from(steps)
}

#[test]
fn the_transmitted_phase_integrates_the_phase_function_over_the_way_out() {
    let mut failures = Vec::new();
    for ior in [1.0, 1.33, 1.6] {
        for g in [-0.8, 0.0, 0.7, 0.98] {
            for into in [-1.0, 0.0, 0.66, 0.75, 1.0] {
                let want = integral(g, into, ior);
                let got = f64::from(transmitted_phase(g as f32, into as f32, ior as f32));
                if (got - want).abs() > 0.005 * want {
                    failures.push(format!(
                        "ior {ior}, g {g}, into {into}: {got:.6}, {want:.6}"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
