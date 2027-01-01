//! The Slang samplers against their densities, the CDF search and the MIS weights.

use orr_math::{DVec3, Vec3};
use shader_math::stats::{SphereGrid, chi_square_p};
use shader_math::*;
use test_util::rng::Rng;

const SAMPLES: usize = 300_000;

#[test]
fn cdf_search_skips_repeated_sums_at_the_target() {
    let real = [0.0, 0.25, 0.25, 0.75, 1.0];
    let fixed = [0, 1 << 30, 1 << 30, 3 << 30, u32::MAX];
    assert_eq!(upper_bound_float(&real[1..2], 0.0), 0);
    assert_eq!(upper_bound_float(&real, 0.0), 1);
    assert_eq!(upper_bound_float(&real, 0.25), 3);
    assert_eq!(upper_bound_float(&real, 0.75), 4);
    assert_eq!(upper_bound_uint(&fixed[1..], 0), 0);
    assert_eq!(upper_bound_uint(&fixed, 0), 1);
    assert_eq!(upper_bound_uint(&fixed, 1 << 30), 3);
    assert_eq!(upper_bound_uint(&fixed, 3 << 30), 4);
}

/// Checks a direction sampler against its density over the sphere: the density integrates
/// to `mass` (1, or less when samples can fall where it is not defined), and the histogram
/// of samples matches it (chi-square p > 0.01). Samples outside `defined` are counted in
/// one cell that expects the rest of the mass.
fn check_directions(
    name: &str,
    mass: Option<f64>,
    defined: impl Fn([f32; 3]) -> bool,
    sample: impl Fn([f32; 2]) -> [f32; 3],
    pdf: impl Fn([f32; 3]) -> f64,
) {
    let grid = SphereGrid { nz: 32, nphi: 64 };
    let probs = grid.integrate(16, |d| if defined(d) { pdf(d) } else { 0.0 });
    let total: f64 = probs.iter().sum();
    if let Some(mass) = mass {
        assert!(
            (total - mass).abs() < 2e-3,
            "{name}: density integrates to {total}"
        );
    }
    assert!(total < 1.0 + 2e-3, "{name}: density integrates to {total}");
    let mut rng = Rng::new(30);
    let mut observed = vec![0.0; grid.cells() + 1];
    for _ in 0..SAMPLES {
        let d = sample([rng.f32(), rng.f32()]);
        let len = Vec3::from(d).length();
        assert!(
            (len - 1.0).abs() < 1e-4,
            "{name}: sample {d:?} is not unit length"
        );
        if defined(d) {
            observed[grid.cell(d)] += 1.0;
        } else {
            observed[grid.cells()] += 1.0;
        }
    }
    let mut expected: Vec<f64> = probs.iter().map(|p| p * SAMPLES as f64).collect();
    expected.push((1.0 - total).max(0.0) * SAMPLES as f64);
    let p = chi_square_p(&observed, &expected);
    assert!(p > 0.01, "{name}: chi-square p = {p}");
}

#[test]
fn hemisphere_sphere_and_cone_match_their_densities() {
    check_directions(
        "cosine hemisphere",
        Some(1.0),
        |_| true,
        sample_cosine_hemisphere,
        |d| f64::from(cosine_hemisphere_pdf(d[2])),
    );
    check_directions(
        "uniform hemisphere",
        Some(1.0),
        |_| true,
        sample_uniform_hemisphere,
        |d| {
            if d[2] > 0.0 {
                1.0 / std::f64::consts::TAU
            } else {
                0.0
            }
        },
    );
    check_directions(
        "uniform sphere",
        Some(1.0),
        |_| true,
        sample_uniform_sphere,
        |_| 1.0 / (2.0 * std::f64::consts::TAU),
    );
    // 0.75 is a band edge of the grid, so the cone's rim does not cut a cell.
    check_directions(
        "cone",
        Some(1.0),
        |_| true,
        |u| sample_cone(u, 0.25),
        |d| {
            if d[2] >= 0.75 {
                f64::from(cone_pdf(0.25))
            } else {
                0.0
            }
        },
    );
    let axis = [0.6, 0.0, 0.8];
    check_directions(
        "von Mises-Fisher",
        Some(1.0),
        |_| true,
        |u| sample_vmf(axis, 4.0, u),
        |d| f64::from(vmf_pdf(4.0, d[0] * axis[0] + d[2] * axis[2])),
    );
}

#[test]
fn bounded_ggx_vndf_matches_its_density() {
    for (v, alpha) in [
        ([0.0, 0.0, 1.0], [0.3, 0.3]),
        ([0.6, 0.0, 0.8], [0.6, 0.6]),
        ([0.3, -0.4, 0.866_025_4], [0.1, 0.5]),
        ([0.998_749_2, 0.0, 0.05], [0.4, 0.4]),
        ([0.0, 0.6, 0.8], [1.0, 1.0]),
    ] {
        let name = format!("ggx v {v:?} alpha {alpha:?}");
        check_directions(
            &name,
            None,
            |l| l[2] > 0.0,
            |u| sample_ggx_vndf_bounded(v, alpha, u),
            |l| f64::from(ggx_vndf_bounded_pdf(v, l, alpha)),
        );
    }
}

#[test]
fn balance_heuristic_is_zero_where_its_technique_has_no_density() {
    assert_eq!(mis_balance(0.0, 0.0), 0.0);
    assert_eq!(mis_balance(0.0, 3.0), 0.0);
    assert_eq!(mis_balance(3.0, 0.0), 1.0);
    assert_eq!(mis_balance(3.0, 1.0), 0.75);
}

#[test]
fn facet_derivative_stays_on_its_side_of_the_basis_switch() {
    let x = 0.8999_f64;
    let y = (1.0 - x * x).sqrt();
    let n = DVec3::new(x, y, 0.0);
    let b = DVec3::new(y, -x, 0.0);
    let dn = b + 0.25 * DVec3::Z;
    let (u, v) = (0.21, -0.14);
    let (du, dv) = (0.15, -0.1);
    // Below the switch t is Z. Its change is the y component of X cross dn divided by y.
    let dt = DVec3::new(0.0, -0.25 / y, 0.0);
    let db = -n - (0.25 * x / y) * DVec3::Z;
    let raw = n - u * DVec3::Z - v * b;
    let d_raw = dn - du * DVec3::Z - u * dt - dv * b - v * db;
    let m = raw.normalize();
    let expected = (d_raw - m * m.dot(d_raw)) / raw.length();
    let actual = DVec3::from_array(
        facet_change(
            n.as_vec3().to_array(),
            [u as f32, v as f32],
            dn.as_vec3().to_array(),
            [du as f32, dv as f32],
        )
        .map(f64::from),
    );
    assert!(
        actual.distance(expected) < 1e-6,
        "{actual:?} vs {expected:?}"
    );
}
