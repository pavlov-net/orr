//! Heitz, Hanika, d'Eon and Dachsbacher's random walk on a Smith GGX microsurface ("Multiple-
//! Scattering Microfacet BSDFs with the Smith Model", 2016), for a conductor with the F82-tint
//! Fresnel and for a dielectric interface. The OpenPBR spec names it the fully accurate account of
//! light scattering more than once between microfacets, which approximations such as the
//! reference's compensation lobe stand in for.
//!
//! A walk starts above the surface along the reversed view, draws the height of each next
//! microfacet hit from the Smith model with uncorrelated heights (uniform), the facet among the
//! normals visible from the ray, and mirror-reflects off it with the facet's Fresnel, until the
//! ray leaves upward. A dielectric's facet also refracts the ray to the other side, where it goes
//! on in the same way below the mirrored surface, until it leaves up or down. The part of a walk
//! that leaves after one reflection is the height-correlated Smith BRDF.
//!
//! Directions are in the shading frame: the normal is +z and alpha.x is along +x.

use orr_math::DVec3;
use shader_math::stats::Rng;

use crate::walk::fresnel;

/// A rough conductor: GGX alphas along x and y and the F82-tint Fresnel's F0 and tint.
#[derive(Clone, Copy, Debug)]
pub struct Conductor {
    pub alpha: [f64; 2],
    pub f0: [f64; 3],
    pub f82_tint: [f64; 3],
}

/// The spec's anisotropic alphas along the stretched tangent and across it, whose root mean square
/// is `alpha`.
pub fn anisotropic_alpha(alpha: f64, anisotropy: f64) -> [f64; 2] {
    let ratio = 1.0 - anisotropy;
    let along = alpha * (2.0 / (1.0 + ratio * ratio)).sqrt();
    [along, ratio * along]
}

/// Walks that have not left after this many hits are dropped; their share is far below the
/// estimates' noise at any alpha up to 1.
const MAX_HITS: u32 = 256;

/// The F82-tint model's b for `f0` and `tint` (adobe's `openpbr_compute_metal_schlick_b_factor`).
fn f82_b(f0: f64, tint: f64) -> f64 {
    let top: f64 = 1.0 - 1.0 / 7.0;
    (f0 + (1.0 - f0) * top.powi(5)) * (1.0 - tint) / (top.powi(6) / 7.0)
}

/// The F82-tint conductor Fresnel at cosine `c` (adobe's `openpbr_metal_schlick_with_f82_tint`).
pub fn f82_fresnel(f0: f64, tint: f64, c: f64) -> f64 {
    let b = f82_b(f0, tint);
    let m = 1.0 - c;
    (f0 + (1.0 - f0 - b * c * m) * m.powi(5)).clamp(0.0, 1.0)
}

/// The cosine-weighted hemispherical average of [`f82_fresnel`]
/// (adobe's `openpbr_metal_average_fresnel_with_f82_tint`).
pub fn f82_average(f0: f64, tint: f64) -> f64 {
    let b = f82_b(f0, tint);
    (f0 + (1.0 - f0) / 21.0 - b / 126.0).clamp(0.0, 1.0)
}

/// What a walk of `Conductor::walk` returns.
#[derive(Clone, Copy, Debug)]
pub struct Walk {
    /// Microfacet hits before the ray left.
    pub hits: u32,
    /// The product of the hits' Fresnel, per channel.
    pub fresnel: [f64; 3],
    /// The direction it left along.
    pub out: DVec3,
}

/// The uniform height distribution's CDF and its inverse, over heights -1..1.
fn c1(h: f64) -> f64 {
    (0.5 * (h + 1.0)).clamp(0.0, 1.0)
}

fn inverse_c1(u: f64) -> f64 {
    (2.0 * u - 1.0).clamp(-1.0, 1.0)
}

/// A Smith GGX microsurface with uniform heights: its alphas along x and y.
#[derive(Clone, Copy)]
struct Smith([f64; 2]);

impl Smith {
    /// Smith's Lambda along `w`, signed as Heitz et al.'s: below -1 for a ray going down.
    fn lambda(self, w: DVec3) -> f64 {
        if w.z >= 1.0 {
            return 0.0;
        }
        if w.z <= -1.0 {
            return -1.0;
        }
        let slope2 = ((self.0[0] * w.x).powi(2) + (self.0[1] * w.y).powi(2)) / (w.z * w.z);
        let root = (1.0 + slope2).sqrt();
        if w.z > 0.0 {
            0.5 * (root - 1.0)
        } else {
            -0.5 * (root + 1.0)
        }
    }

    /// The height of the next hit of a ray along `w` from height `h`, or `None` if it leaves.
    fn next_height(self, w: DVec3, h: f64, u: f64) -> Option<f64> {
        if w.z >= 1.0 {
            return None;
        }
        if w.z <= -1.0 {
            return Some(inverse_c1(u * c1(h)));
        }
        if w.z == 0.0 {
            return Some(h);
        }
        let lambda = self.lambda(w);
        // The chance that the ray leaves: the Smith shadowing from height h, 0 going down.
        let leaves = if w.z > 0.0 { c1(h).powf(lambda) } else { 0.0 };
        if u > 1.0 - leaves {
            return None;
        }
        Some(inverse_c1(c1(h) / (1.0 - u).powf(1.0 / lambda)))
    }

    /// A normal visible from `w` (unit, toward where the ray came from, either side of the
    /// surface), by Dupuy and Benyoub's spherical caps (2023).
    fn visible_normal(self, w: DVec3, u: [f64; 2]) -> DVec3 {
        let ws = DVec3::new(self.0[0] * w.x, self.0[1] * w.y, w.z).normalize();
        let phi = std::f64::consts::TAU * u[0];
        let z = (1.0 - u[1]) * (1.0 + ws.z) - ws.z;
        let s = (1.0 - z * z).max(0.0).sqrt();
        let h = DVec3::new(s * phi.cos(), s * phi.sin(), z) + ws;
        DVec3::new(self.0[0] * h.x, self.0[1] * h.y, h.z.max(0.0)).normalize()
    }
}

impl Conductor {
    /// The energy single scattering with the separable Smith term, G1(v) G1(l), loses from `view`
    /// (unit, toward the viewer, above the surface) with a white Fresnel: 1 less the mean G1(l)
    /// over the visible normals.
    pub fn separable_loss(&self, view: DVec3) -> f64 {
        const POINTS: u32 = 1 << 14;
        let surface = Smith(self.alpha);
        let kept: f64 = (0..POINTS)
            .map(|i| {
                let u = f64::from(i) + 0.5;
                let m = surface.visible_normal(
                    view,
                    [
                        (u / std::f64::consts::GOLDEN_RATIO).fract(),
                        u / f64::from(POINTS),
                    ],
                );
                let l = m * (2.0 * view.dot(m)) - view;
                if l.z > 0.0 {
                    1.0 / (1.0 + surface.lambda(l))
                } else {
                    0.0
                }
            })
            .sum();
        1.0 - kept / f64::from(POINTS)
    }

    /// One walk from `view` (unit, toward the viewer, above the surface).
    pub fn walk(&self, view: DVec3, rng: &mut Rng) -> Option<Walk> {
        let surface = Smith(self.alpha);
        let mut w = -view;
        let mut h = 1.0 + inverse_c1(0.999);
        let mut fresnel = [1.0; 3];
        for hits in 0..MAX_HITS {
            match surface.next_height(w, h, rng.f64()) {
                None => {
                    return Some(Walk {
                        hits,
                        fresnel,
                        out: w,
                    });
                }
                Some(next) => h = next,
            }
            let back = -w;
            let m = surface.visible_normal(back, [rng.f64(), rng.f64()]);
            let c = back.dot(m);
            for (f, ch) in fresnel.iter_mut().zip(0..3) {
                *f *= f82_fresnel(self.f0[ch], self.f82_tint[ch], c);
            }
            w = m * (2.0 * c) - back;
        }
        None
    }

    /// The Fresnel factor of light that meets two or more microfacets from `view`, per channel:
    /// its energy with this Fresnel over its energy with a white one, over all of it and by the
    /// cosine it leaves at, from `walks` walks. `None` if none of them hit twice.
    pub fn multiple_scattering_fresnel(
        &self,
        view: DVec3,
        walks: usize,
        seed: u64,
    ) -> Option<MultipleFresnel> {
        let mut rng = Rng::new(seed);
        let mut sum = [[0.0f64; 3]; EXIT_BINS];
        let mut count = [0usize; EXIT_BINS];
        for _ in 0..walks {
            let Some(w) = self.walk(view, &mut rng) else {
                continue;
            };
            if w.hits >= 2 {
                let bin = ((w.out.z * EXIT_BINS as f64) as usize).min(EXIT_BINS - 1);
                count[bin] += 1;
                for c in 0..3 {
                    sum[bin][c] += w.fresnel[c];
                }
            }
        }
        let total: usize = count.iter().sum();
        if total == 0 {
            return None;
        }
        let all = [0, 1, 2].map(|c| sum.iter().map(|s| s[c]).sum::<f64>() / total as f64);
        let by_exit = std::array::from_fn(|b| {
            if count[b] == 0 {
                all
            } else {
                sum[b].map(|s| s / count[b] as f64)
            }
        });
        Some(MultipleFresnel { all, by_exit })
    }
}

/// Bins of the cosine light leaves at, even in the cosine, for [`MultipleFresnel`].
const EXIT_BINS: usize = 8;

/// What [`Conductor::multiple_scattering_fresnel`] returns.
#[derive(Clone, Copy, Debug)]
pub struct MultipleFresnel {
    /// Over all of the light, per channel.
    pub all: [f64; 3],
    /// Of the light leaving in each bin of [`EXIT_BINS`], or `all` where none does.
    by_exit: [[f64; 3]; EXIT_BINS],
}

impl MultipleFresnel {
    /// The factor of the light leaving at cosine `cos`, linear between the bins' centers and
    /// held past the outer ones.
    pub fn toward(&self, cos: f64) -> [f64; 3] {
        let x = (cos.clamp(0.0, 1.0) * EXIT_BINS as f64 - 0.5).clamp(0.0, (EXIT_BINS - 1) as f64);
        let low = (x as usize).min(EXIT_BINS - 2);
        let t = x - low as f64;
        [0, 1, 2].map(|c| self.by_exit[low][c] * (1.0 - t) + self.by_exit[low + 1][c] * t)
    }
}

/// A rough dielectric interface: its GGX alphas along x and y, the IOR below it over the one
/// above, and the share of light each microfacet reflects from above by its cosine,
/// [`fresnel`]'s or a thin film's. No facet absorbs, so it reflects the same share
/// along the refracted path from below.
#[derive(Clone, Copy, Debug)]
pub struct Dielectric<F> {
    pub alpha: [f64; 2],
    pub eta: f64,
    pub reflectance: F,
}

/// The interface of GGX alphas `alpha` and relative IOR `eta` without a film.
pub fn plain_dielectric(alpha: [f64; 2], eta: f64) -> Dielectric<impl Fn(f64) -> f64> {
    Dielectric {
        alpha,
        eta,
        reflectance: move |c| fresnel(eta, c),
    }
}

impl<F: Fn(f64) -> f64> Dielectric<F> {
    /// The share of the light from `view` (unit, above the surface) that leaves upward, after any
    /// number of reflections and refractions, from `walks` walks.
    pub fn albedo(&self, view: DVec3, walks: usize, seed: u64) -> f64 {
        self.share(view, walks, seed, |light| light.z > 0.0)
    }

    /// The share of the light from `view` that leaves along directions `counts` accepts, whose z is
    /// negative below the surface, after any number of reflections and refractions.
    pub fn share(
        &self,
        view: DVec3,
        walks: usize,
        seed: u64,
        counts: impl Fn(DVec3) -> bool,
    ) -> f64 {
        let surface = Smith(self.alpha);
        let mut rng = Rng::new(seed);
        let down = -view;
        let mut sum = 0.0;
        for i in 0..walks {
            let u = (i as f64 + 0.5) / walks as f64;
            let Some(h) = surface.next_height(down, 1.0, u) else {
                continue;
            };
            // Both ways on from the first hit, by their shares: most of what a smooth interface
            // reflects then has no noise.
            let m = surface.visible_normal(view, [rng.f64(), rng.f64()]);
            let reflected = (self.reflectance)(m.dot(view));
            for (share, reflects) in [(reflected, true), (1.0 - reflected, false)] {
                if share > 0.0
                    && self
                        .leaves(down, h, m, reflects, &mut rng)
                        .is_some_and(&counts)
                {
                    sum += share;
                }
            }
        }
        sum / walks as f64
    }

    /// The share of the light from `view` that one reflection sends upward past the separable
    /// Smith term G1(view) G1(light), as adobe's reference has it.
    pub fn separable_albedo(&self, view: DVec3) -> f64 {
        const POINTS: usize = 64;
        let surface = Smith(self.alpha);
        let mut sum = 0.0;
        for i in 0..POINTS * POINTS {
            let u = [i % POINTS, i / POINTS].map(|x| (x as f64 + 0.5) / POINTS as f64);
            let m = surface.visible_normal(view, u);
            let c = view.dot(m);
            let light = m * (2.0 * c) - view;
            if light.z > 0.0 {
                sum += (self.reflectance)(c) / (1.0 + surface.lambda(light));
            }
        }
        sum / (POINTS * POINTS) as f64
    }

    /// Where a ray along `w` from above leaves once it has met the facet `m` at height `h`, and
    /// reflected off it or refracted.
    fn leaves(
        &self,
        mut w: DVec3,
        mut h: f64,
        mut m: DVec3,
        mut reflects: bool,
        rng: &mut Rng,
    ) -> Option<DVec3> {
        let surface = Smith(self.alpha);
        // `w`, `h` and `m` are in the frame of the side the ray is on, whose normal points into
        // that side: the other side's is mirrored.
        let mut above = true;
        for _ in 0..MAX_HITS {
            let c = -w.dot(m);
            if reflects {
                w = w.reflect(m);
            } else {
                let ratio = if above { 1.0 / self.eta } else { self.eta };
                let cos_t = (1.0 - ratio * ratio * (1.0 - c * c)).max(0.0).sqrt();
                w = (w * ratio + m * (ratio * c - cos_t)).normalize();
                w.z = -w.z;
                h = -h;
                above = !above;
            }
            match surface.next_height(w, h, rng.f64()) {
                None => return Some(if above { w } else { w.with_z(-w.z) }),
                Some(next) => h = next,
            }
            m = surface.visible_normal(-w, [rng.f64(), rng.f64()]);
            let c = -w.dot(m);
            let reflected = if above {
                (self.reflectance)(c)
            } else {
                // From above, the same path meets the facet at the refracted ray's cosine. Past the
                // critical angle there is none.
                let outside = 1.0 - self.eta * self.eta * (1.0 - c * c);
                if outside > 0.0 {
                    (self.reflectance)(outside.sqrt())
                } else {
                    1.0
                }
            };
            reflects = rng.f64() < reflected;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(mu: f64) -> DVec3 {
        DVec3::new((1.0 - mu * mu).sqrt(), 0.0, mu)
    }

    /// The height-correlated Smith single-scattering albedo of a white GGX conductor from
    /// `mu`, by midpoint quadrature over the light's hemisphere.
    fn correlated_single_albedo(alpha: f64, mu: f64) -> f64 {
        let v = view(mu);
        let lambda = |z: f64| 0.5 * ((1.0 + alpha * alpha * (1.0 - z * z) / (z * z)).sqrt() - 1.0);
        let (n_mu, n_phi) = (400u32, 400u32);
        let mut sum = 0.0;
        for i in 0..n_mu {
            let z = (f64::from(i) + 0.5) / f64::from(n_mu);
            for j in 0..n_phi {
                let phi = (f64::from(j) + 0.5) / f64::from(n_phi) * std::f64::consts::PI;
                let s = (1.0 - z * z).sqrt();
                let l = DVec3::new(s * phi.cos(), s * phi.sin(), z);
                let m = (v + l).normalize();
                let d = alpha * alpha
                    / (std::f64::consts::PI * (m.z * m.z * (alpha * alpha - 1.0) + 1.0).powi(2));
                let g = 1.0 / (1.0 + lambda(mu) + lambda(z));
                // f cos over the hemisphere: both azimuth halves, d(mu) d(phi).
                sum += d * g / (4.0 * mu) * 2.0;
            }
        }
        sum / f64::from(n_mu) * (std::f64::consts::PI / f64::from(n_phi))
    }

    /// With a white Fresnel every walk leaves, so the albedo is 1, and the walks that leave after
    /// one hit reflect the height-correlated Smith BRDF's albedo.
    #[test]
    fn a_white_walk_keeps_energy_and_scatters_once_as_correlated_smith() {
        let walks = 200_000u32;
        for (alpha, mu) in [(0.25, 0.9), (1.0, 1.0), (1.0, 0.3), (0.5, 0.1)] {
            let white = Conductor {
                alpha: [alpha; 2],
                f0: [1.0; 3],
                f82_tint: [1.0; 3],
            };
            let mut rng = Rng::new(7);
            let (mut left, mut once) = (0usize, 0usize);
            for _ in 0..walks {
                if let Some(w) = white.walk(view(mu), &mut rng) {
                    assert!(w.out.z > 0.0, "a walk left downward: {w:?}");
                    left += 1;
                    once += usize::from(w.hits == 1);
                }
            }
            let n = f64::from(walks);
            assert!(
                left as f64 / n > 1.0 - 1e-4,
                "alpha {alpha}, mu {mu}: {left} of {walks} left"
            );
            let single = once as f64 / n;
            let expected = correlated_single_albedo(alpha, mu);
            let se = (expected * (1.0 - expected) / n).sqrt();
            assert!(
                (single - expected).abs() < 4.0 * se + 1e-3,
                "alpha {alpha}, mu {mu}: single scattering {single} against {expected}"
            );
        }
    }

    /// The light a dielectric passes from uniform light above is its squared IOR ratio times what
    /// it passes from below, whatever its roughness: reciprocity over the whole hemisphere.
    #[test]
    fn a_dielectric_walk_passes_light_alike_from_either_side() {
        const COSINES: u32 = 64;
        let passed = |alpha, eta: f64| {
            let interface = plain_dielectric([alpha; 2], eta);
            let sum: f64 = (0..COSINES)
                .map(|i| {
                    let mu = ((f64::from(i) + 0.5) / f64::from(COSINES)).sqrt();
                    1.0 - interface.albedo(view(mu), 1 << 12, u64::from(i))
                })
                .sum();
            sum / f64::from(COSINES)
        };
        for alpha in [0.1, 0.4, 1.0] {
            let (down, up) = (passed(alpha, 1.5), passed(alpha, 1.0 / 1.5));
            assert!(
                (down / (2.25 * up) - 1.0).abs() < 0.01,
                "alpha {alpha}: {down} from above, {up} from below"
            );
        }
    }
}
