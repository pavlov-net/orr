use std::sync::LazyLock;

use super::*;

const DIAMETER: f64 = 20.0;

/// The radiance seen along a ray of zenith cosine `mu` through a slab whose source per unit of
/// optical depth is `source` of the depth above.
fn march(total: f64, mu: f64, source: impl Fn(f64) -> f64) -> f64 {
    let steps = 1000;
    let depth = |i: usize| level_depth(i as f64 / f64::from(steps), total);
    (0..steps as usize)
        .map(|i| {
            let (from, to) = (depth(i), depth(i + 1));
            let above = 0.5 * (from + to);
            let path = if mu < 0.0 { above } else { total - above };
            source(above) * (-path / mu.abs()).exp() * (to - from) / mu.abs()
        })
        .sum()
}

/// The cosine between directions of zenith cosines `a` and `b` and azimuths `azimuth` apart.
fn cosine(a: f64, b: f64, azimuth: f64) -> f64 {
    a * b + ((1.0 - a * a) * (1.0 - b * b)).sqrt() * azimuth.cos()
}

/// The march a renderer makes: sunlight of unit irradiance scattered once by the phase function,
/// and `scattered`, the source at a depth of sunlight scattered before.
fn sunlit_march(
    droplets: &Droplets,
    total: f64,
    mu_sun: f64,
    (mu, azimuth): (f64, f64),
    scattered: impl Fn(f64) -> f64,
) -> f64 {
    let phase = droplets.broad_albedo * droplets.phase(cosine(mu_sun, mu, azimuth));
    march(total, mu, |above| {
        phase * (-above / mu_sun).exp() + scattered(above)
    })
}

/// The solver at one depth: solving the whole table takes more than a CPU test's time limit.
struct Solved<'a> {
    droplets: &'a Droplets,
    total: f64,
    suns: &'a [f64],
    views: &'a [(f64, f64)],
    solution: Solution,
}

impl<'a> Solved<'a> {
    fn new(droplets: &'a Droplets, total: f64, suns: &'a [f64], views: &'a [(f64, f64)]) -> Self {
        let mu_view: Vec<f64> = views.iter().map(|v| v.0).collect();
        Self {
            droplets,
            total,
            suns,
            views,
            solution: solve(
                droplets,
                &spaced_depths(total, SUN_SIZE[1]),
                suns,
                &mu_view,
                MODES,
            ),
        }
    }

    /// The march with the solution's source, for sun `s` and view `v`.
    fn radiance(&self, s: usize, v: usize) -> f64 {
        let azimuth = self.views[v].1;
        let at_level = |level: usize| -> f64 {
            let modes = &self.solution.sun[(level * self.suns.len() + s) * self.views.len() + v];
            cosine_series(modes, azimuth)
        };
        sunlit_march(
            self.droplets,
            self.total,
            self.suns[s],
            self.views[v],
            |above| {
                let level = axis(level_coordinate(above, self.total), SUN_SIZE[1]);
                linear([level], |[i]| [at_level(i)])[0]
            },
        )
    }
}

const TOTALS: [f64; 4] = [0.05, 2.0, 30.0, MAX_DEPTH];

/// Droplets that absorb nothing keep every flux: the sun's, and at every point the light of a sky
/// and a ground of the same radiance, which is a sky seen from the other side.
#[test]
fn a_slab_that_absorbs_nothing_keeps_the_light() {
    let droplets = Droplets::new(DIAMETER, 1.0);
    let views = [-1.0, -0.7, -0.1, 0.1, 0.7, 1.0];
    for total in TOTALS {
        let solution = solve(
            &droplets,
            &spaced_depths(total, 9),
            &[0.02, 0.5, 1.0],
            &views,
            1,
        );
        for [back, on] in solution.flux {
            assert!((back + on - 1.0).abs() < 1e-5, "{total}: {back} and {on}");
        }
        for (sky, ground) in solution.sky.iter().zip(solution.sky.iter().rev()) {
            assert!(
                (sky + ground - 1.0).abs() < 1e-4,
                "{total}: {sky} and {ground}"
            );
        }
    }
}

/// Swapping the sun and the eye changes the light the slab reflects by the ratio of their
/// cosines.
#[test]
fn reflection_is_reciprocal() {
    let droplets = Droplets::new(DIAMETER, 1.0);
    for (total, a, b, azimuth) in [
        (0.3, 0.9, 0.2, 0.4),
        (3.0, 0.6, 0.35, 2.0),
        (40.0, 0.15, 0.45, 3.0),
    ] {
        let (suns, views) = ([a, b], [(-b, azimuth), (-a, azimuth)]);
        let solved = Solved::new(&droplets, total, &suns, &views);
        let [forward, back] = [0, 1].map(|i| solved.radiance(i, i) / suns[i]);
        assert!(
            (forward / back - 1.0).abs() < 0.03,
            "{total}, {a}, {b}: {forward} and {back}"
        );
    }
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Photons through a slab of `total` optical depth of the droplets themselves, their whole phase
/// function unsplit: the radiance along each of `views`, a zenith cosine and an azimuth from the
/// sun's, for unit irradiance facing the sun, and its standard error.
///
/// The Henyey-Greenstein lobe is so narrow that the few photons it sends straight at the eye
/// would be all the noise, so its light is the mean over a cap of `CAP` radians about each view.
fn photons(total: f64, albedo: f64, mu_sun: f64, views: &[(f64, f64)]) -> Vec<(f64, f64)> {
    const BATCHES: usize = 64;
    const PHOTONS: usize = 5000;
    const CAP: f64 = 0.1;
    const CHORDS: usize = 4096;
    const RINGS: usize = 2000;
    let g_hg = f64::exp(-0.0990567 / (DIAMETER - 1.67154));
    let g_d = f64::exp(-2.20679 / (DIAMETER + 3.91029) - 0.428934);
    let alpha = f64::exp(3.62489 - 8.29288 / (DIAMETER + 5.52825));
    let w_d = f64::exp(-0.599085 / (DIAMETER - 0.641583) - 0.665888);
    let sine = |c: f64| (1.0 - c * c).max(0.0).sqrt();
    let draw = |g: f64, u: f64| {
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
        ((1.0 + g * g - s * s) / (2.0 * g)).clamp(-1.0, 1.0)
    };
    let draine = |c: f64| {
        (1.0 - g_d * g_d) / (4.0 * PI * (1.0 + g_d * g_d - 2.0 * g_d * c).powf(1.5))
            * (1.0 + alpha * c * c)
            / (1.0 + alpha * (1.0 + 2.0 * g_d * g_d) / 3.0)
    };
    let rings: Vec<(f64, f64)> = (0..RINGS)
        .map(|k| {
            let c = draw(g_hg, (k as f64 + 0.5) / RINGS as f64);
            (c, sine(c))
        })
        .collect();
    // The phase function at each length of the chord between two directions, which is even in the
    // angle near the peak. The lobe's part is its mean over a cap: the share of the lobe's rings
    // that lies in the cap, over the cap's solid angle.
    let table = parallel(CHORDS + 1, |i| {
        let chord = 2.0 * i as f64 / CHORDS as f64;
        let c = 1.0 - 0.5 * chord * chord;
        let s = sine(c);
        let inside: f64 = rings
            .iter()
            .map(|&(ring_c, ring_s)| {
                let reach = CAP.cos() - c * ring_c;
                (reach / (s * ring_s).max(1e-12)).clamp(-1.0, 1.0).acos() / PI
            })
            .sum();
        let lobe = inside / RINGS as f64 / (2.0 * PI * (1.0 - CAP.cos()));
        (1.0 - w_d) * lobe + w_d * draine(c)
    });
    let phase = |c: f64| {
        let x = (2.0 - 2.0 * c).max(0.0).sqrt() * (0.5 * CHORDS as f64);
        let i = (x as usize).min(CHORDS - 1);
        table[i] + (table[i + 1] - table[i]) * (x - i as f64)
    };
    // Directions of travel, with z down and the sun's light toward +x.
    let toward: Vec<[f64; 3]> = views
        .iter()
        .map(|&(mu, azimuth)| [sine(mu) * azimuth.cos(), sine(mu) * azimuth.sin(), mu])
        .collect();
    let batches = parallel(BATCHES, |batch| {
        let mut random = Random(batch as u64 * 0x1234_5678_9abc);
        let mut sums = vec![0.0; views.len()];
        for _ in 0..PHOTONS {
            let mut d = [sine(mu_sun), 0.0, mu_sun];
            let (mut z, mut weight) = (0.0, mu_sun);
            loop {
                z -= (1.0 - random.next()).ln() * d[2];
                if !(0.0..=total).contains(&z) {
                    break;
                }
                weight *= albedo;
                for (sum, v) in sums.iter_mut().zip(&toward) {
                    let c = d[0] * v[0] + d[1] * v[1] + d[2] * v[2];
                    let left = if v[2] > 0.0 { total - z } else { z };
                    *sum += weight * phase(c) * (-left / v[2].abs()).exp() / v[2].abs();
                }
                let broad = random.next() < w_d;
                let c = loop {
                    let c = draw(if broad { g_d } else { g_hg }, random.next());
                    if !broad || random.next() * (1.0 + alpha) < 1.0 + alpha * c * c {
                        break c;
                    }
                };
                let (sin_phi, cos_phi) = (2.0 * PI * random.next()).sin_cos();
                let sign = 1f64.copysign(d[2]);
                let a = -1.0 / (sign + d[2]);
                let b = d[0] * d[1] * a;
                let t = [1.0 + sign * d[0] * d[0] * a, sign * b, -sign * d[0]];
                let u = [b, sign + d[1] * d[1] * a, -d[1]];
                let s = sine(c);
                d = std::array::from_fn(|i| c * d[i] + s * (cos_phi * t[i] + sin_phi * u[i]));
            }
        }
        sums.iter()
            .map(|s| s / PHOTONS as f64)
            .collect::<Vec<f64>>()
    });
    (0..views.len())
        .map(|v| {
            let n = BATCHES as f64;
            let mean = batches.iter().map(|b| b[v]).sum::<f64>() / n;
            let square = batches.iter().map(|b| (b[v] - mean).powi(2)).sum::<f64>();
            (mean, (square / (n * (n - 1.0))).sqrt())
        })
        .collect()
}

const SUNS: [f64; 2] = [0.9, 0.15];
const VIEWS: [(f64, f64); 4] = [(-0.9, 0.6), (-0.4, 2.5), (-0.3, 1.0), (0.6, 2.2)];

/// Marches of a slab of `total` optical depth of the droplets themselves, one per sun and view,
/// against photons through the unsplit droplets, in reflection and transmission. The margin over
/// the photons' noise is for the source's interpolation, the split peak and the curvature of the
/// light over a cap.
fn assert_matches_photons(albedo: f64, total: f64, march: impl Fn(usize, usize) -> f64) {
    for (s, mu_sun) in SUNS.into_iter().enumerate() {
        let want = photons(total, albedo, mu_sun, &VIEWS);
        for (v, (want, noise)) in want.into_iter().enumerate() {
            let got = march(s, v);
            let (mu, azimuth) = VIEWS[v];
            assert!(
                (got - want).abs() < 0.04 * want + 3.0 * noise,
                "albedo {albedo}, depth {total}, sun {mu_sun}, view {mu} at {azimuth}: \
                 {got} against {want} with noise {noise}"
            );
        }
    }
}

#[test]
fn a_solved_slab_matches_photons() {
    let droplets = Droplets::new(DIAMETER, 1.0);
    let depth = 6.0;
    let solved = Solved::new(&droplets, depth * droplets.broad_share, &SUNS, &VIEWS);
    assert_matches_photons(1.0, depth, |s, v| solved.radiance(s, v));
}

/// The tables.
mod slow {
    use super::*;

    static SLAB: LazyLock<Slab> = LazyLock::new(|| Slab::new(Droplets::new(DIAMETER, 1.0)));

    /// The march with the table's source.
    fn radiance(slab: &Slab, total: f64, mu_sun: f64, mu_view: f64, azimuth: f64) -> f64 {
        let view = (mu_view, azimuth);
        sunlit_march(slab.droplets(), total, mu_sun, view, |above| {
            slab.sun(total, above, mu_sun, mu_view, azimuth)
        })
    }

    #[test]
    #[ignore = "slow"]
    fn the_sky_and_the_ground_light_every_point_alike() {
        for total in TOTALS {
            for depth in spaced_depths(total, 9) {
                for mu in [-0.7, 0.1, 1.0] {
                    let sum = SLAB.sky(total, depth, mu) + SLAB.ground(total, depth, mu);
                    assert!((sum - 1.0).abs() < 2e-3, "{total}, {depth}, {mu}: {sum}");
                }
            }
        }
    }

    #[test]
    #[ignore = "slow"]
    fn the_tables_reflection_is_reciprocal() {
        for total in [0.3, 3.0, 40.0] {
            for (a, b, azimuth) in [(0.9, 0.2, 0.4), (0.6, 0.35, 2.0), (0.15, 0.45, 3.0)] {
                let forward = radiance(&SLAB, total, a, -b, azimuth) / a;
                let back = radiance(&SLAB, total, b, -a, azimuth) / b;
                assert!(
                    (forward / back - 1.0).abs() < 0.03,
                    "{total}, {a}, {b}: {forward} and {back}"
                );
            }
        }
    }

    fn assert_march_matches(slab: &Slab, albedo: f64, total: f64) {
        let broad = total * slab.droplets().broad_share;
        assert_matches_photons(albedo, total, |s, v| {
            let (mu, azimuth) = VIEWS[v];
            radiance(slab, broad, SUNS[s], mu, azimuth)
        });
    }

    #[test]
    #[ignore = "slow"]
    fn a_march_matches_photons() {
        for total in [0.6, 6.0, 60.0] {
            assert_march_matches(&SLAB, 1.0, total);
        }
        let absorbing = Slab::new(Droplets::new(DIAMETER, 0.99));
        assert_march_matches(&absorbing, 0.99, 60.0);
    }
}
