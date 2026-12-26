//! The glare's CPU models: orr_output's committed tables against the fit, and the PSF, FFT
//! kernel and band pyramid they come from.

use tests::output::glare_model::pyramid::{self, Plane};
use tests::output::glare_model::{TABLES, encircled_rgb, fft, fft_kernel, fit, psf};

/// `cargo run -p xtask -- regen` rewrites orr_output's `src/glare_tables.rs`.
#[test]
fn the_committed_glare_tables_match_the_fit() {
    test_util::dirs::check_or_regen("crates/orr_output/src/glare_tables.rs", &fit::source());
}

#[test]
fn tables_are_non_negative_and_keep_energy() {
    for first in &TABLES {
        for row in first {
            for c in 0..3 {
                assert!(row.iter().all(|w| w[c] >= 0.0), "{row:?}");
                let sum: f64 = row.iter().map(|w| w[c]).sum();
                assert!((sum - 1.0).abs() < 1e-9, "{sum}");
            }
        }
    }
}

#[test]
fn cpu_fit_keeps_uniform_fields_and_point_energy() {
    let w: Vec<f64> = TABLES[0][4].iter().map(|w| w[1]).collect();
    let size = [96, 64];
    let input = Plane::dense(size, vec![1.5; 96 * 64]);
    let downs = pyramid::downsamples(&input, 1);
    let out = pyramid::compose(&input, &downs, &pyramid::fold(&w, downs.len()));
    for v in &out.data {
        assert!((v / 1.5 - 1.0).abs() < 1e-9, "{v}");
    }
    let size = [1024; 2];
    let input = Plane::impulse(size, [512, 512], 1.0);
    let out = pyramid::compose(&input, &pyramid::downsamples(&input, 1), &w);
    assert!((out.sum() - 1.0).abs() < 1e-9, "{}", out.sum());
}

/// The kernel's energy outside each radius against the PSF's, from 2 pixels out to 512,
/// at F-numbers across the range and both resolutions. Inside 8 pixels the lattice disc
/// the kernel is summed over differs in shape from the PSF's circle, which shows for the
/// spikes: up to 0.10 at f/22, where the kernel is the table itself.
#[test]
fn fft_kernel_matches_psf_encircled_energy() {
    let kernel = fft_kernel();
    let reach: i64 = 520;
    let (mut near, mut far): (f64, f64) = (0.0, 0.0);
    // Pixels at F-number n and level 2 are those at n / 2 and level 1, so level 2 takes only the
    // F-numbers whose halves level 1 leaves out.
    let level_1 = [4.0, 5.6, 8.0, 11.0, 16.0, 22.0].map(|n| (1, n));
    let level_2 = [4.0, 5.6, 11.0].map(|n| (2, n));
    for (first_level, n) in level_1.into_iter().chain(level_2) {
        let u = fft::Kernel::texels(n, first_level);
        let pitch = f64::from(1u32 << first_level) * psf::REFERENCE_PITCH_UM;
        // Energy and pixel count per squared distance.
        let mut shells = vec![([0.0; 3], 0u64); (reach * reach) as usize + 1];
        let mut total = [0.0; 3];
        for dy in 0..=reach {
            for dx in 0..=reach {
                let d2 = dx * dx + dy * dy;
                if d2 > reach * reach {
                    continue;
                }
                // The pattern is mirror symmetric in both axes, so one pixel stands for its mirror
                // images, taken from every quadrant in turn.
                let mirrored = (1 + u64::from(dx > 0)) * (1 + u64::from(dy > 0));
                let [x, y] = [dx, dy].map(|d| if d % 2 == 0 { d } else { -d });
                let e = kernel.energy(x, y, u).map(|e| e * mirrored as f64);
                let s = &mut shells[d2 as usize];
                for c in 0..3 {
                    s.0[c] += e[c];
                    total[c] += e[c];
                }
                s.1 += mirrored;
            }
        }
        let mut inside = [0.0; 3];
        let mut count = 0;
        let mut next = 2.0;
        for (d2, &(e, k)) in shells.iter().enumerate().filter(|(_, s)| s.1 > 0) {
            for c in 0..3 {
                inside[c] += e[c];
            }
            count += k;
            let r = (d2 as f64).sqrt();
            if r < next || r > 512.0 {
                continue;
            }
            next = r * 2.0;
            let area_radius = (count as f64 / std::f64::consts::PI).sqrt();
            let psf = encircled_rgb(area_radius, n, pitch);
            for c in 0..3 {
                let error = ((1.0 - inside[c]) / (1.0 - psf[c]) - 1.0).abs();
                let worst = if r < 8.0 { &mut near } else { &mut far };
                *worst = worst.max(error);
            }
        }
        for (total, kappa) in total.iter().zip(kernel.kappa) {
            // Each spike past the reach carries kappa / distance.
            let past = kappa * kernel.spikes.len() as f64 / (reach as f64 * u);
            assert!(
                (total + past - 1.0).abs() < 1e-4,
                "level {first_level} f/{n}: {total} inside, {past} past"
            );
        }
    }
    log::info!(
        "fft kernel: energy outside a radius within {near:.3} of the PSF's inside 8 pixels, {far:.3} past"
    );
    assert!(near < 0.12 && far < 0.02, "{near}, {far}");
}
