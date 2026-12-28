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

/// A rough conductor: GGX alphas along x and y, and the F82-tint Fresnel's F0, tint and weight.
#[derive(Clone, Copy, Debug)]
pub struct Conductor {
    pub alpha: [f64; 2],
    pub f0: [f64; 3],
    pub f82_tint: [f64; 3],
    pub weight: f64,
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
pub(crate) struct Smith(pub(crate) [f64; 2]);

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
    pub(crate) fn visible_normal(self, w: DVec3, u: [f64; 2]) -> DVec3 {
        let ws = DVec3::new(self.0[0] * w.x, self.0[1] * w.y, w.z).normalize();
        let phi = std::f64::consts::TAU * u[0];
        let z = (1.0 - u[1]) * (1.0 + ws.z) - ws.z;
        let s = (1.0 - z * z).max(0.0).sqrt();
        let h = DVec3::new(s * phi.cos(), s * phi.sin(), z) + ws;
        DVec3::new(self.0[0] * h.x, self.0[1] * h.y, h.z.max(0.0)).normalize()
    }

    /// GGX's density of the normal `m`, over the area of the facets seen from `v`, projected along
    /// it.
    fn seen(self, v: DVec3, m: DVec3) -> f64 {
        let slope2 = (m.x / self.0[0]).powi(2) + (m.y / self.0[1]).powi(2);
        let ellipse = std::f64::consts::PI * self.0[0] * self.0[1];
        1.0 / (ellipse * (slope2 + m.z * m.z).powi(2) * v.z * (1.0 + self.lambda(v)))
    }

    /// The cosine at which the facets that mirror `v` into `l` see `v`, and the density per solid
    /// angle of the visible normals' mirror directions there.
    fn mirrored(self, v: DVec3, l: DVec3) -> Option<(f64, f64)> {
        let m = (v + l).normalize();
        let c = v.dot(m);
        (m.z > 0.0 && c > 0.0).then(|| (c, 0.25 * self.seen(v, m)))
    }

    /// The same for the facets that refract `v` into `l` on the other side, whose IOR is `eta`
    /// times that of the side of `v`.
    pub(crate) fn refracted(self, v: DVec3, l: DVec3, eta: f64) -> Option<(f64, f64)> {
        let m = v + l * eta;
        let m = (m * m.z.signum()).normalize();
        let (vm, lm) = (v.dot(m), l.dot(m));
        let jacobian = eta * eta * -lm / (vm + eta * lm).powi(2);
        (vm > 0.0 && lm < 0.0).then(|| (vm, self.seen(v, m) * vm * jacobian))
    }
}

impl Conductor {
    /// The Smith term with height-correlated masking and shadowing over the separable one, for
    /// `view` and `wi` above the surface.
    pub fn correlation(&self, view: DVec3, wi: DVec3) -> f64 {
        let surface = Smith(self.alpha);
        let (v, l) = (surface.lambda(view), surface.lambda(wi));
        (1.0 + v) * (1.0 + l) / (1.0 + v + l)
    }

    /// One walk from `view` (unit, toward the viewer, above the surface).
    pub fn walk(&self, view: DVec3, rng: &mut Rng) -> Option<Walk> {
        self.walk_through(view, rng, |_, _, _, _| ())
    }

    /// [`Conductor::walk`], calling `meet` at every hit, before it reflects, with the number of
    /// hits before it, the ray's direction, the height and the product of the earlier hits' Fresnel.
    fn walk_through(
        &self,
        view: DVec3,
        rng: &mut Rng,
        mut meet: impl FnMut(u32, DVec3, f64, [f64; 3]),
    ) -> Option<Walk> {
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
            meet(hits, w, h, fresnel);
            let back = -w;
            let m = surface.visible_normal(back, [rng.f64(), rng.f64()]);
            let c = back.dot(m);
            for (f, ch) in fresnel.iter_mut().zip(0..3) {
                *f *= self.weight * f82_fresnel(self.f0[ch], self.f82_tint[ch], c);
            }
            w = m * (2.0 * c) - back;
        }
        None
    }

    /// The light that a facet reflects from a ray along `w` at height `h` toward `wi` and out of
    /// the surface, per solid angle and channel: Heitz et al.'s phase function and the Smith
    /// shadowing from `h`.
    fn leaving(&self, w: DVec3, h: f64, wi: DVec3) -> [f64; 3] {
        let surface = Smith(self.alpha);
        let Some((c, mirrored)) = surface.mirrored(-w, wi) else {
            return [0.0; 3];
        };
        let f = mirrored * c1(h).powf(surface.lambda(wi));
        [0, 1, 2].map(|ch| f * self.weight * f82_fresnel(self.f0[ch], self.f82_tint[ch], c))
    }

    /// The light that meets two or more microfacets from `view`, by the direction it leaves in:
    /// its energy is that of `walks` walks, and its shape what the first `SHAPE_HITS` of their hits
    /// after a first reflect toward each direction.
    pub fn multiple_scattering(&self, view: DVec3, walks: usize, seed: u64) -> MultipleScattering {
        let mut rng = Rng::new(seed);
        // An isotropic surface scatters alike to either side of the plane of the view.
        let mirrored = self.alpha[0] == self.alpha[1];
        let mut held = MultipleScattering {
            alpha: self.alpha,
            view,
            azimuth: view.y.atan2(view.x),
            nodes: vec![[0.0; 3]; RADII * AZIMUTHS],
        };
        let directions: Vec<(DVec3, f64)> = (0..RADII * AZIMUTHS)
            .map(|i| held.direction(i / AZIMUTHS, i % AZIMUTHS))
            .collect();
        let mut met = 0usize;
        let mut energy = [0.0f64; 3];
        for _ in 0..walks {
            let walk = self.walk_through(view, &mut rng, |n, w, h, fresnel| {
                if n == 0 || met == SHAPE_HITS {
                    return;
                }
                met += 1;
                for (i, &(direction, _)) in directions.iter().enumerate() {
                    if mirrored && i % AZIMUTHS > AZIMUTHS / 2 {
                        continue;
                    }
                    let f = self.leaving(w, h, direction);
                    for c in 0..3 {
                        held.nodes[i][c] += fresnel[c] * f[c];
                    }
                }
            });
            if let Some(w) = walk.filter(|w| w.hits >= 2) {
                for c in 0..3 {
                    energy[c] += w.fresnel[c] / walks as f64;
                }
            }
        }
        if mirrored {
            for row in held.nodes.as_chunks_mut::<AZIMUTHS>().0 {
                for turn in 1..AZIMUTHS / 2 {
                    row[AZIMUTHS - turn] = row[turn];
                }
            }
        }
        for c in 0..3 {
            let shape: f64 = held
                .nodes
                .iter()
                .zip(&directions)
                .map(|(f, (_, solid_angle))| f[c] * solid_angle)
                .sum();
            let scale = if shape > 0.0 { energy[c] / shape } else { 0.0 };
            held.nodes.iter_mut().for_each(|f| f[c] *= scale);
        }
        held
    }
}

/// Hits after a walk's first that shape [`Conductor::multiple_scattering`].
const SHAPE_HITS: usize = 1 << 12;

/// The directions [`MultipleScattering`] holds.
const RADII: usize = 24;
const AZIMUTHS: usize = 32;

/// What [`Conductor::multiple_scattering`] returns: BSDF times cosine by the slope of the normal
/// that mirrors the view into the direction, over the alphas. That follows the light around the
/// mirror direction at any roughness, and along an anisotropic surface's grooves. The slopes of an
/// azimuth end at the horizon, and are even in the inverse hyperbolic sine of their length.
#[derive(Clone, Debug)]
pub struct MultipleScattering {
    alpha: [f64; 2],
    view: DVec3,
    /// The view's, which the azimuths start from.
    azimuth: f64,
    /// By length and then azimuth.
    nodes: Vec<[f64; 3]>,
}

impl MultipleScattering {
    /// The inverse hyperbolic sine of the length that mirrors the view into the horizon at `phi`.
    fn end(&self, phi: f64) -> f64 {
        // The normal (x r, y r, 1) mirrors the view v up to v.z (x^2 + y^2) r^2 = 2 (v.x x + v.y y) r + v.z.
        let (x, y) = (self.alpha[0] * phi.cos(), self.alpha[1] * phi.sin());
        let a = self.view.z * (x * x + y * y);
        let b = self.view.x * x + self.view.y * y;
        ((b + (b * b + a * self.view.z).sqrt()) / a).asinh()
    }

    /// The direction of a node and the solid angle it stands for.
    fn direction(&self, row: usize, column: usize) -> (DVec3, f64) {
        let turn = std::f64::consts::TAU / AZIMUTHS as f64;
        let phi = self.azimuth + column as f64 * turn;
        let step = self.end(phi) / RADII as f64;
        let r = ((row as f64 + 0.5) * step).sinh();
        let slope = [self.alpha[0] * r * phi.cos(), self.alpha[1] * r * phi.sin()];
        let m = DVec3::new(slope[0], slope[1], 1.0).normalize();
        let c = self.view.dot(m);
        let slopes = self.alpha[0] * self.alpha[1] * r * (1.0 + r * r).sqrt() * step * turn;
        (m * (2.0 * c) - self.view, 4.0 * c * m.z.powi(3) * slopes)
    }

    /// BSDF times cosine toward `wi`, above the surface: linear between the directions held, and
    /// falling to 0 at the horizon.
    pub fn eval(&self, wi: DVec3) -> [f64; 3] {
        let m = self.view + wi;
        let slope = [m.x / m.z / self.alpha[0], m.y / m.z / self.alpha[1]];
        let phi = slope[1].atan2(slope[0]);
        let x = slope[0].hypot(slope[1]).asinh() / self.end(phi) * RADII as f64;
        let fade = (2.0 * (RADII as f64 - x)).clamp(0.0, 1.0);
        let x = (x - 0.5).clamp(0.0, (RADII - 1) as f64);
        let row = (x as usize).min(RADII - 2);
        let turns = (phi - self.azimuth) / std::f64::consts::TAU;
        let y = turns.rem_euclid(1.0) * AZIMUTHS as f64;
        let column = y as usize;
        let (s, t) = (x - row as f64, y - column as f64);
        let node = |r: usize, c: usize| self.nodes[r * AZIMUTHS + c % AZIMUTHS];
        let corners = [
            (node(row, column), (1.0 - s) * (1.0 - t)),
            (node(row, column + 1), (1.0 - s) * t),
            (node(row + 1, column), s * (1.0 - t)),
            (node(row + 1, column + 1), s * t),
        ];
        [0, 1, 2].map(|c| fade * corners.iter().map(|(f, w)| f[c] * w).sum::<f64>())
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
                        .leaves(down, h, m, reflects, &mut rng, |_, _, _| ())
                        .is_some_and(&counts)
                {
                    sum += share;
                }
            }
        }
        sum / walks as f64
    }

    /// Where one walk from `view` (unit, above the surface) leaves, its z negative below the
    /// surface.
    pub fn scatter(&self, view: DVec3, rng: &mut Rng) -> Option<DVec3> {
        self.walk(view, rng, |_, _, _| ())
    }

    /// [`Self::scatter`], and the walk's estimate of the BSDF from `view` toward `light` times its
    /// cosine, without refraction's scale of radiance: what every facet the walk meets sends there
    /// past the rest.
    pub fn scatter_toward(&self, view: DVec3, light: DVec3, rng: &mut Rng) -> (f64, Option<DVec3>) {
        let surface = Smith(self.alpha);
        let shadowing = surface.lambda(light.with_z(light.z.abs()));
        let mut sum = 0.0;
        let left = self.walk(view, rng, |v, h, above| {
            // In the frame of the ray's side, as `v`.
            let l = if above { light } else { light.with_z(-light.z) };
            sum += if l.z > 0.0 {
                surface.mirrored(v, l).map_or(0.0, |(c, density)| {
                    self.reflected(above, c) * density * c1(h).powf(shadowing)
                })
            } else {
                let eta = if above { self.eta } else { 1.0 / self.eta };
                surface.refracted(v, l, eta).map_or(0.0, |(c, density)| {
                    (1.0 - self.reflected(above, c)) * density * c1(-h).powf(shadowing)
                })
            };
        });
        (sum, left)
    }

    /// One walk from `view`, calling `meet` at every facet it meets, as [`Self::leaves`] does.
    fn walk(
        &self,
        view: DVec3,
        rng: &mut Rng,
        mut meet: impl FnMut(DVec3, f64, bool),
    ) -> Option<DVec3> {
        let surface = Smith(self.alpha);
        let h = surface.next_height(-view, 1.0, rng.f64())?;
        meet(view, h, true);
        let m = surface.visible_normal(view, [rng.f64(), rng.f64()]);
        let reflects = rng.f64() < self.reflected(true, m.dot(view));
        self.leaves(-view, h, m, reflects, rng, meet)
    }

    /// The share of the light a facet reflects that a ray on the side `above` meets at cosine `c`.
    fn reflected(&self, above: bool, c: f64) -> f64 {
        if above {
            return (self.reflectance)(c);
        }
        // From above, the same path meets the facet at the refracted ray's cosine. Past the
        // critical angle there is none.
        let outside = 1.0 - self.eta * self.eta * (1.0 - c * c);
        if outside > 0.0 {
            (self.reflectance)(outside.sqrt())
        } else {
            1.0
        }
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
    /// reflected off it or refracted. Calls `meet` at every facet after it with the direction back
    /// along the ray and the height, both in the frame of the ray's side, and whether that is above.
    fn leaves(
        &self,
        mut w: DVec3,
        mut h: f64,
        mut m: DVec3,
        mut reflects: bool,
        rng: &mut Rng,
        mut meet: impl FnMut(DVec3, f64, bool),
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
            meet(-w, h, above);
            m = surface.visible_normal(-w, [rng.f64(), rng.f64()]);
            reflects = rng.f64() < self.reflected(above, -w.dot(m));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shader_math::stats::SphereGrid;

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

    /// A white surface's light that meets two or more facets is all that single scattering loses.
    #[test]
    fn a_white_surface_scatters_again_what_single_scattering_loses() {
        for (alpha, mu) in [(0.25, 0.7), (0.36, 0.3), (1.0, 1.0), (1.0, 0.3)] {
            let white = Conductor {
                alpha: [alpha; 2],
                f0: [1.0; 3],
                f82_tint: [1.0; 3],
                weight: 1.0,
            };
            let multiple = white.multiple_scattering(view(mu), 100_000, 3);
            let albedo: f64 = SphereGrid { nz: 80, nphi: 64 }
                .integrate(1, |d| {
                    if d[2] > 0.0 {
                        multiple.eval(d.map(f64::from).into())[0]
                    } else {
                        0.0
                    }
                })
                .iter()
                .sum();
            let lost = 1.0 - correlated_single_albedo(alpha, mu);
            assert!(
                (albedo - lost).abs() < 0.02 * lost,
                "alpha {alpha}, mu {mu}: {albedo} against {lost}"
            );
        }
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
                weight: 1.0,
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

    /// The light a smooth white surface scatters again near the mirror direction is what the walks
    /// that hit it more than once leave there.
    #[test]
    fn a_smooth_surface_keeps_its_second_scattering_near_the_mirror_direction() {
        const WALKS: usize = 400_000;
        const CELLS: u32 = 60;
        let (z_half, phi_half) = (0.1, 0.2);
        for (alpha, mu) in [([0.04, 0.04], 0.3), ([0.3, 0.02], 0.5)] {
            let white = Conductor {
                alpha,
                f0: [1.0; 3],
                f82_tint: [1.0; 3],
                weight: 1.0,
            };
            // The azimuth from the mirror direction, which lies along -x.
            let near = |w: DVec3| (w.z - mu).abs() < z_half && (-w.y).atan2(-w.x).abs() < phi_half;
            let multiple = white.multiple_scattering(view(mu), WALKS, 3);
            let mut held = 0.0;
            for i in 0..CELLS * CELLS {
                let at = |i: u32, half: f64| {
                    ((f64::from(i) + 0.5) / f64::from(CELLS) * 2.0 - 1.0) * half
                };
                let (z, phi) = (mu + at(i / CELLS, z_half), at(i % CELLS, phi_half));
                let s = (1.0 - z * z).sqrt();
                held += multiple.eval(DVec3::new(-s * phi.cos(), -s * phi.sin(), z))[0];
            }
            held *= 4.0 * z_half * phi_half / f64::from(CELLS * CELLS);
            let mut rng = Rng::new(9);
            let left = (0..WALKS)
                .filter_map(|_| white.walk(view(mu), &mut rng))
                .filter(|w| w.hits >= 2 && near(w.out))
                .count() as f64
                / WALKS as f64;
            assert!(
                (held - left).abs() < 0.1 * left,
                "alpha {alpha:?}, mu {mu}: {held} against {left}"
            );
        }
    }
    /// What walks send toward each direction adds up to where they leave, on both sides of a
    /// rough interface seen from either.
    #[test]
    fn dielectric_walks_send_light_where_they_leave() {
        const WALKS: usize = 1 << 16;
        for eta in [1.6, 1.0 / 1.6] {
            let interface = plain_dielectric([0.5; 2], eta);
            let v = view(0.6);
            for side in [1.0, -1.0] {
                let mut rng = Rng::new(5);
                let mut sent = 0.0;
                for _ in 0..WALKS {
                    let light = DVec3::from(rng.unit().map(f64::from));
                    let light = light.with_z(side * light.z.abs());
                    sent += interface.scatter_toward(v, light, &mut rng).0;
                }
                sent *= std::f64::consts::TAU / WALKS as f64;
                let left = interface.share(v, WALKS, 3, |l| l.z * side > 0.0);
                assert!(
                    (sent - left).abs() < 0.015,
                    "eta {eta}, side {side}: {sent} against {left}"
                );
            }
        }
    }
}
