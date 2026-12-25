//! orr_lighting's thin-film reflectance (`film`) against the film's Airy sum integrated over the
//! CIE 1931 color matching functions in linear Rec.2020, each normalized to unit area.

use lighting_math::film_reflectance;
use openpbr_ref::film::{CMF_LAST_NM, rec2020_cmf};
use orr_color::CIE_1931_CMF_FIRST_NM;
use orr_math::DVec3;

#[derive(Clone, Copy, Debug)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    fn add(self, o: Self) -> Self {
        Self {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }

    fn sub(self, o: Self) -> Self {
        Self {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }

    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }

    fn div(self, o: Self) -> Self {
        let d = o.norm2();
        Self {
            re: (self.re * o.re + self.im * o.im) / d,
            im: (self.im * o.re - self.re * o.im) / d,
        }
    }

    fn norm2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    fn sqrt(self) -> Self {
        let r = self.norm2().sqrt();
        let re = ((r + self.re) / 2.0).max(0.0).sqrt();
        let im = ((r - self.re) / 2.0).max(0.0).sqrt();
        Self {
            re,
            im: if self.im < 0.0 { -im } else { im },
        }
    }

    fn exp_i(phase: f64) -> Self {
        Self {
            re: phase.cos(),
            im: phase.sin(),
        }
    }
}

/// The s and p amplitude reflection coefficients from IOR `n1` into `n2` at cosine `cos_i`, the
/// cosine past the interface (on the decaying branch, as adobe's `openpbr_snell_cos_unified`
/// takes it) and the s and p transmission coefficients.
fn fresnel(cos_i: Complex, n1: Complex, n2: Complex) -> ([Complex; 2], Complex, [Complex; 2]) {
    let one = Complex::real(1.0);
    let ratio = n1.div(n2);
    let sin2 = ratio.mul(ratio).mul(one.sub(cos_i.mul(cos_i)));
    let mut cos_t = one.sub(sin2).sqrt();
    if n2.mul(cos_t).im < 0.0 {
        cos_t = Complex::real(0.0).sub(cos_t);
    }
    let (a, b) = (n1.mul(cos_i), n2.mul(cos_t));
    let (c, d) = (n2.mul(cos_i), n1.mul(cos_t));
    let two_a = a.add(a);
    let r = [a.sub(b).div(a.add(b)), c.sub(d).div(c.add(d))];
    let t = [two_a.div(a.add(b)), two_a.div(c.add(d))];
    (r, cos_t, t)
}

/// Gulbrandsen's complex IOR from reflectance `r` and edge tint `g`, as adobe computes it.
fn gulbrandsen(r: f64, g: f64) -> Complex {
    let r = r.clamp(0.0, 0.99);
    let sr = r.sqrt();
    let n = (1.0 - g) * (1.0 + sr) / (1.0 - sr) + g * (1.0 - r) / (1.0 + r);
    let k2 = ((n + 1.0) * (n + 1.0) * r - (n - 1.0) * (n - 1.0)) / (1.0 - r);
    Complex {
        re: n,
        im: k2.max(0.0).sqrt(),
    }
}

/// A film's reflectance by wavelength in nm: the Airy sum over the film's internal reflections,
/// averaged over the two polarizations.
fn airy(
    cos_i: f64,
    exterior: f64,
    film: f64,
    base: Complex,
    thickness: f64,
) -> impl Fn(f64) -> f64 {
    let (n1, n2) = (Complex::real(exterior), Complex::real(film));
    let (r12, cos_film, t12) = fresnel(Complex::real(cos_i), n1, n2);
    let (r23, _, _) = fresnel(cos_film, n2, base);
    let path = 2.0 * std::f64::consts::PI * 2.0 * film * thickness * cos_film.re;
    let t21_scale = Complex::real(film * cos_film.re / (exterior * cos_i));
    let through = t12.map(|t| t.mul(t).mul(t21_scale));
    let r21 = r12.map(|r| Complex::real(0.0).sub(r));
    move |nm| {
        if cos_film.re <= 0.0 {
            return 1.0;
        }
        let phase = Complex::exp_i(path / nm);
        let mut sum = 0.0;
        for p in 0..2 {
            let round = r23[p].mul(phase);
            let inside = Complex::real(1.0).sub(r21[p].mul(round));
            let r = r12[p].add(through[p].mul(round).div(inside));
            sum += 0.5 * r.norm2();
        }
        sum
    }
}

/// The Rec.2020 color matching functions every 0.5 nm, the CIE table's linearly interpolated.
fn color_matching() -> Vec<(f64, DVec3)> {
    let steps = ((CMF_LAST_NM - CIE_1931_CMF_FIRST_NM) * 2.0).round() as usize;
    (0..=steps)
        .map(|i| {
            let nm = CIE_1931_CMF_FIRST_NM + i as f64 / 2.0;
            (nm, rec2020_cmf(nm))
        })
        .collect()
}

/// The film's reflectance integrated over each channel's color matching function.
fn integrated(cmf: &[(f64, DVec3)], f: impl Fn(f64) -> f64) -> DVec3 {
    let (mut sum, mut area) = (DVec3::ZERO, DVec3::ZERO);
    for &(nm, w) in cmf {
        sum += w * f(nm);
        area += w;
    }
    sum / area
}

/// How far `film` may be from the integrated Airy sum. Belcour and Barla's series weighs order m
/// by 2 |R_s - T| (R12 R23)^(m/2) = 2 |R_s - T| rho^m times the sensitivity S(m x) at path
/// difference x: `film`'s sensitivities are within [`FIT`] of the tabulated functions' transform at
/// orders 1 to 3, and past them it puts a lobe of magnitude at most 1 in place of S(m x). Plus
/// float rounding.
///
/// S takes an integral an order and only adds to the bound, so it is left out where `error` is
/// within the rest.
fn bound(
    cmf: &[(f64, DVec3)],
    error: f64,
    cos_i: f64,
    exterior: f64,
    film: f64,
    base: Complex,
    nm: f64,
) -> f64 {
    let (n1, n2) = (Complex::real(exterior), Complex::real(film));
    let (r12, cos_film, _) = fresnel(Complex::real(cos_i), n1, n2);
    if cos_film.re <= 0.0 {
        return 1e-5;
    }
    let (r23, _, _) = fresnel(cos_film, n2, base);
    let x = 2.0 * film * nm * cos_film.re;
    let with = |sensitivity: &dyn Fn(f64) -> f64| {
        let polarized = |p: usize| {
            let (big_r12, big_r23) = (r12[p].norm2(), r23[p].norm2());
            let t = 1.0 - big_r12;
            let returned = t * t * big_r23 / (1.0 - big_r12 * big_r23);
            let rho = (big_r12 * big_r23).sqrt();
            let fitted = FIT * (rho + rho * rho + rho.powi(3));
            let mut tail = 0.0;
            let mut weight = rho.powi(4);
            let mut m = 4.0;
            while weight > 1e-7 {
                tail += weight * (1.0 + sensitivity(m * x));
                weight *= rho;
                m += 1.0;
            }
            0.5 * 2.0 * (returned - t).abs() * (fitted + tail)
        };
        polarized(0) + polarized(1) + 1e-5
    };
    let least = with(&|_| 0.0);
    if error <= least {
        return least;
    }
    with(&|x| sensitivity(cmf, x))
}

/// The largest channel's magnitude of the tabulated functions' transform at path difference `x`.
fn sensitivity(cmf: &[(f64, DVec3)], x: f64) -> f64 {
    let tau = 2.0 * std::f64::consts::PI;
    let re = integrated(cmf, |nm| (tau * x / nm).cos());
    let im = integrated(cmf, |nm| (tau * x / nm).sin());
    (0..3).map(|c| re[c].hypot(im[c])).fold(0.0, f64::max)
}

/// The most each of `film`'s sensitivities is from the transform of the tabulated color
/// matching functions.
const FIT: f64 = 0.005;

/// Films of IOR 1.2 to 2.4 from 30 nm to 3 um, lit from air or from inside glass, over air,
/// dielectrics below and above them and over silver and gold, from normal incidence to grazing:
/// within the fit's error and the tail lobe's of the integrated Airy sum.
#[test]
fn film_reflectance_integrates_the_airy_sum_over_the_spectrum() {
    let cmf = color_matching();
    let metals: [(&str, [f32; 3], [f32; 3]); 2] = [
        ("silver", [0.988, 0.985, 0.975], [0.995, 0.995, 0.998]),
        ("gold", [0.944, 0.776, 0.373], [0.998, 0.981, 0.751]),
    ];
    let mut failures = Vec::new();
    for film in [1.2f32, 1.4, 1.5, 2.0, 2.4] {
        for thickness in [
            30.0f32, 60.0, 100.0, 200.0, 400.0, 600.0, 800.0, 1500.0, 3000.0,
        ] {
            for cos_i in [1.0f32, 0.8, 0.5, 0.3, 0.15, 0.05, 0.02] {
                for (exterior, base) in [
                    (1.0f32, 1.0f32),
                    (1.0, 1.2),
                    (1.0, 1.5),
                    (1.0, 2.4),
                    (1.5, 1.0),
                ] {
                    let [got, _] =
                        film_reflectance(cos_i, exterior, film, base, [[0.5; 3]; 2], thickness);
                    let base = Complex::real(f64::from(base));
                    let (c, x, f, t) = (
                        f64::from(cos_i),
                        f64::from(exterior),
                        f64::from(film),
                        f64::from(thickness),
                    );
                    let want = integrated(&cmf, airy(c, x, f, base, t));
                    let error = (0..3)
                        .map(|ch| (f64::from(got[ch]) - want[ch]).abs())
                        .fold(0.0, f64::max);
                    let bound = bound(&cmf, error, c, x, f, base, t);
                    if error > bound {
                        failures.push(format!(
                            "film {film} of {thickness} nm from IOR {exterior} over IOR {}, cos {cos_i}: {got:?} against {want:?}, bound {bound:.4}",
                            base.re
                        ));
                    }
                }
                for (name, f0, f82) in metals {
                    let [_, got] = film_reflectance(cos_i, 1.0, film, 1.5, [f0, f82], thickness);
                    let (c, f, t) = (f64::from(cos_i), f64::from(film), f64::from(thickness));
                    for ch in 0..3 {
                        let base = gulbrandsen(f64::from(f0[ch]), f64::from(f82[ch]));
                        let want = integrated(&cmf, airy(c, 1.0, f, base, t))[ch];
                        let e = (f64::from(got[ch]) - want).abs();
                        let bound = bound(&cmf, e, c, 1.0, f, base, t);
                        if e > bound {
                            failures.push(format!(
                                "film {film} of {thickness} nm over {name}, cos {cos_i}, channel {ch}: {} against {want}, bound {bound:.4}",
                                got[ch]
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// At grazing from inside glass, the film's top reflects everything (r12 = -1), and so does a base
/// of air past its critical angle: the film reflects everything, never NaN.
#[test]
fn grazing_light_inside_glass_is_reflected() {
    for cos_i in [0.0f32, 1e-9, 1e-8, 1e-7] {
        for film in [1.6f32, 2.0] {
            for thickness in [30.0f32, 200.0] {
                let [got, _] = film_reflectance(cos_i, 1.5, film, 1.0, [[0.5; 3]; 2], thickness);
                for g in got {
                    assert!(
                        (0.99..=1.0).contains(&g),
                        "film {film} of {thickness} nm, cos {cos_i}: {got:?}"
                    );
                }
            }
        }
    }
}

/// A film of the exterior's IOR leaves the bare interface's reflectance, whatever its thickness.
#[test]
fn a_film_that_matches_the_exterior_leaves_the_base() {
    for cos_i in [1.0f32, 0.6, 0.2] {
        for thickness in [100.0f32, 500.0] {
            let [got, _] = film_reflectance(cos_i, 1.0, 1.0, 1.5, [[0.5; 3]; 2], thickness);
            let c = f64::from(cos_i);
            let want = airy(c, 1.0, 1.0, Complex::real(1.5), 0.0)(500.0);
            for g in got {
                assert!(
                    (f64::from(g) - want).abs() < 1e-5,
                    "cos {cos_i}: {got:?} against {want}"
                );
            }
        }
    }
}
