//! Light scattered more than once inside a plane-parallel slab of cloud, solved with the
//! matrix-operator (adding-doubling) method and an azimuthal Fourier series, and tabulated for a
//! ray march to read.

pub(crate) mod solver;

use std::f64::consts::{FRAC_PI_2, PI};

use solver::{Solution, solve};

use crate::parallel::parallel;
use crate::reference::phase::FogPhase;
use crate::shaders::clouds::{
    SLAB_DEPTHS, SLAB_KNEE, SLAB_MOST, SLAB_SUNS, SLAB_TOTALS, SLAB_VIEWS,
};

/// Texels of the sunlit table across broad optical depth, depth, the sun's elevation and the
/// view's zenith angle.
pub const SUN_SIZE: [usize; 4] = [
    SLAB_TOTALS as usize,
    SLAB_DEPTHS as usize,
    SLAB_SUNS as usize,
    SLAB_VIEWS as usize,
];
/// Fourier modes in azimuth of the sunlit table.
pub const MODES: usize = 8;
/// The largest broad optical depth of a table; thicker slabs read it.
pub const MAX_DEPTH: f64 = SLAB_MOST as f64;
/// The broad optical depth at which the tables' logarithmic coordinates turn from linear.
pub const DEPTH_KNEE: f64 = SLAB_KNEE as f64;

/// The sun's cosine at the tables' lowest elevation, where they hold the limit toward the horizon.
const GRAZING: f64 = 1e-4;

/// The droplets' scattering, split into light that a scattering barely turns and light that it
/// spreads.
///
/// Their phase function is Jendersie and d'Eon's
/// [fit of Mie scattering](https://doi.org/10.1145/3587421.3595409) (2023), $(1 - w_D)
/// \operatorname{HG}(g_\mathrm{HG}) + w_D \operatorname{Draine}(g_D, \alpha)$. The *peak* is the
/// share $f = g_\mathrm{HG} (1 - w_D)$ of all scattering, and counts as not scattered at all. The
/// *broad* rest is the whole Draine lobe and the remaining $(1 - g_\mathrm{HG})(1 - w_D)$ of the
/// Henyey-Greenstein lobe as isotropic scattering, which keeps the fit's mean cosine.
///
/// The peak leaves a medium of extinction `broad_share` times the droplets' and albedo
/// `broad_albedo`. Every optical depth a [`Slab`] takes is that medium's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Droplets {
    /// The broad medium's extinction over the droplets'.
    pub broad_share: f64,
    /// The broad medium's single-scattering albedo.
    pub broad_albedo: f64,
    /// The isotropic share of the broad phase function; the rest is Draine's.
    pub isotropic: f64,
    /// Draine's $g$.
    pub g: f64,
    /// Draine's $\alpha$.
    pub alpha: f64,
}

impl Droplets {
    /// Droplets of `diameter` µm, from 5 to 50, and single-scattering albedo `albedo`.
    pub fn new(diameter: f64, albedo: f64) -> Self {
        assert!((5.0..=50.0).contains(&diameter), "diameter {diameter} um");
        assert!((0.0..=1.0).contains(&albedo), "albedo {albedo}");
        let FogPhase {
            g_hg,
            g_d: g,
            alpha,
            w_d: draine,
        } = FogPhase::new(diameter);
        let peak = g_hg * (1.0 - draine);
        let broad_share = 1.0 - albedo * peak;
        Self {
            broad_share,
            broad_albedo: albedo * (1.0 - peak) / broad_share,
            isotropic: 1.0 - draine / (1.0 - peak),
            g,
            alpha,
        }
    }

    /// The broad phase function, per steradian, at the cosine `cosine` between the view ray and
    /// the direction toward the light.
    pub fn phase(&self, cosine: f64) -> f64 {
        let (g, a) = (self.g, self.alpha);
        let hg = (1.0 - g * g) / (1.0 + g * g - 2.0 * g * cosine).powf(1.5);
        let draine = hg * (1.0 + a * cosine * cosine) / (1.0 + a * (1.0 + 2.0 * g * g) / 3.0);
        (self.isotropic + (1.0 - self.isotropic) * draine) / (4.0 * PI)
    }
}

/// The scattered light inside uniform slabs of cloud of every optical depth.
///
/// Along a view ray in direction $d$, with $s$ the direction toward the sun, $z$ the zenith,
/// broad extinction $\sigma$, broad optical depth $t$ above the point and $T$ of the whole slab,
/// the radiance scattered toward the eye per meter is
///
/// $$
/// \sigma \left[ E \left( a\,p(d \cdot s)\, e^{-t / (s \cdot z)} + J \right) +
/// L_\mathrm{sky} J_\mathrm{sky} + L_\mathrm{ground} J_\mathrm{ground} \right]
/// $$
///
/// with $E$ the sun's irradiance on a plane facing it, $a$ `broad_albedo`, $p$
/// [`Droplets::phase`], $J$ [`sun`](Self::sun), $J_\mathrm{sky}$ [`sky`](Self::sky) and
/// $J_\mathrm{ground}$ [`ground`](Self::ground), and the medium attenuates it by $e^{-\sigma l}$.
///
/// The tables are linear between texel centers at whole numbers $c_i$ from 0 to $n_i - 1$, with
/// the first axis varying slowest:
///
/// - Optical depth: $c / (n - 1) = \ln(1 + \min(T, T_\mathrm{max}) / k) /
///   \ln(1 + T_\mathrm{max} / k)$, with $k$ [`DEPTH_KNEE`] and $T_\mathrm{max}$ [`MAX_DEPTH`].
/// - Depth: with $\ell(x) = \ln(1 + x / k)$, $c / (n - 1) = \frac{1}{2} +
///   \frac{\ell(t) - \ell(T - t)}{2 \ell(T)}$.
/// - Sun: $c / (n - 1) = \sqrt{\frac{2}{\pi} \arcsin(s \cdot z)}$.
/// - View: $c / (n - 1) = \arccos(d \cdot z) / \pi$.
#[derive(Clone, Debug)]
pub struct Slab {
    droplets: Droplets,
    sun: Vec<[f32; MODES]>,
    sky: Vec<f32>,
    flux: Vec<[f32; 2]>,
    diffuse: Vec<f32>,
}

impl Slab {
    /// Solves the slabs of `droplets`, on every core.
    pub fn new(droplets: Droplets) -> Self {
        let [depths, levels, suns, views] = SUN_SIZE;
        let at = |i: usize, n: usize| i as f64 / (n - 1) as f64;
        let mu_sun: Vec<f64> = (0..suns)
            .map(|i| (FRAC_PI_2 * at(i, suns).powi(2)).sin().max(GRAZING))
            .collect();
        let mu_view: Vec<f64> = (0..views).map(|i| (PI * at(i, views)).cos()).collect();
        let solutions = parallel(depths - 1, |i| {
            let total = depth_at(at(i + 1, depths));
            solve(
                &droplets,
                &spaced_depths(total, levels),
                &mu_sun,
                &mu_view,
                MODES,
            )
        });

        let mut slab = Self {
            droplets,
            // A slab of no depth scatters nothing and lets all light through.
            sun: vec![[0.0; MODES]; levels * suns * views],
            sky: Vec::with_capacity(depths * levels * views),
            flux: vec![[0.0, 1.0]; suns],
            diffuse: vec![0.0],
        };
        // Once-scattered light of the sky's half of all directions.
        let thin: Vec<f32> = mu_view
            .iter()
            .map(|&mu| solver::hemisphere(&droplets, mu) as f32)
            .collect();
        for _ in 0..levels {
            slab.sky.extend(&thin);
        }
        for Solution {
            sun,
            sky,
            flux,
            diffuse,
        } in solutions
        {
            for (texel, value) in sun.chunks_exact(views).enumerate() {
                let mu = mu_sun[texel % suns];
                slab.sun.extend(
                    value
                        .iter()
                        .map(|v| std::array::from_fn(|m| (v[m] / mu) as f32)),
                );
            }
            slab.sky.extend(sky.iter().map(|&v| v as f32));
            slab.flux.extend(flux.iter().map(|f| f.map(|v| v as f32)));
            slab.diffuse.push(diffuse as f32);
        }
        slab
    }

    /// The droplets the slab is made of.
    pub fn droplets(&self) -> &Droplets {
        &self.droplets
    }

    /// The table behind [`sun`](Self::sun): [`SUN_SIZE`] texels, each the coefficients of
    /// $\cos(m \phi)$ for $m$ from 0, for unit irradiance on level ground: $J / (s \cdot z)$.
    pub fn sun_texels(&self) -> &[[f32; MODES]] {
        &self.sun
    }

    /// The table behind [`sky`](Self::sky), over the optical depth, depth and view axes of
    /// [`SUN_SIZE`].
    pub fn sky_texels(&self) -> &[f32] {
        &self.sky
    }

    /// The table behind [`reflectance`](Self::reflectance) and
    /// [`transmittance`](Self::transmittance), in that order, over the optical depth and sun
    /// axes of [`SUN_SIZE`].
    pub fn flux_texels(&self) -> &[[f32; 2]] {
        &self.flux
    }

    /// The table behind [`diffuse_reflectance`](Self::diffuse_reflectance), over the optical
    /// depth axis of [`SUN_SIZE`].
    pub fn diffuse_texels(&self) -> &[f32] {
        &self.diffuse
    }

    /// Radiance per unit of broad optical depth, scattered toward the eye from sunlight that has
    /// scattered before, for unit irradiance on a plane facing the sun. The slab has optical
    /// depth `total`, `above` of it over the point; `mu_sun` and `mu_view` are the zenith cosines
    /// of the direction toward the sun and of the view ray, and `azimuth` is the angle between
    /// them about the zenith. Zero for a sun below the horizon.
    pub fn sun(&self, total: f64, above: f64, mu_sun: f64, mu_view: f64, azimuth: f64) -> f64 {
        let [depths, levels, suns, views] = SUN_SIZE;
        let modes = linear(
            [
                axis(depth_coordinate(total), depths),
                axis(level_coordinate(above, total), levels),
                axis(sun_coordinate(mu_sun), suns),
                axis(view_coordinate(mu_view), views),
            ],
            |[a, b, c, d]| self.sun[((a * levels + b) * suns + c) * views + d].map(f64::from),
        );
        let series: f64 = cosine_series(&modes, azimuth);
        mu_sun.max(0.0) * series
    }

    /// Radiance per unit of broad optical depth, scattered toward the eye from a sky of unit
    /// radiance over the slab, once or more. Arguments as for [`sun`](Self::sun).
    pub fn sky(&self, total: f64, above: f64, mu_view: f64) -> f64 {
        let [depths, levels, _, views] = SUN_SIZE;
        linear(
            [
                axis(depth_coordinate(total), depths),
                axis(level_coordinate(above, total), levels),
                axis(view_coordinate(mu_view), views),
            ],
            |[a, b, c]| [f64::from(self.sky[(a * levels + b) * views + c])],
        )[0]
    }

    /// As [`sky`](Self::sky), from a ground of unit radiance under the slab. The light the slab
    /// sends back to the ground is the ground's to reflect.
    pub fn ground(&self, total: f64, above: f64, mu_view: f64) -> f64 {
        self.sky(total, total - above, -mu_view)
    }

    /// The share of the sun's light the slab sends back up.
    pub fn reflectance(&self, total: f64, mu_sun: f64) -> f64 {
        self.fluxes(total, mu_sun)[0]
    }

    /// The share of the sun's light that leaves the slab below, scattered or not.
    pub fn transmittance(&self, total: f64, mu_sun: f64) -> f64 {
        self.fluxes(total, mu_sun)[1]
    }

    fn fluxes(&self, total: f64, mu_sun: f64) -> [f64; 2] {
        let [depths, _, suns, _] = SUN_SIZE;
        linear(
            [
                axis(depth_coordinate(total), depths),
                axis(sun_coordinate(mu_sun), suns),
            ],
            |[a, b]| self.flux[a * suns + b].map(f64::from),
        )
    }

    /// The share of light arriving evenly from every direction on one side, as from a sky or a
    /// diffuse ground, that the slab sends back.
    pub fn diffuse_reflectance(&self, total: f64) -> f64 {
        linear([axis(depth_coordinate(total), SUN_SIZE[0])], |[a]| {
            [f64::from(self.diffuse[a])]
        })[0]
    }
}

fn knee_log(x: f64) -> f64 {
    (x / DEPTH_KNEE).ln_1p()
}

fn depth_coordinate(total: f64) -> f64 {
    knee_log(total.min(MAX_DEPTH)) / knee_log(MAX_DEPTH)
}

fn depth_at(coordinate: f64) -> f64 {
    DEPTH_KNEE * (coordinate * knee_log(MAX_DEPTH)).exp_m1()
}

fn level_coordinate(above: f64, total: f64) -> f64 {
    if total == 0.0 {
        return 0.5;
    }
    0.5 + 0.5 * (knee_log(above) - knee_log(total - above)) / knee_log(total)
}

/// The depth at `coordinate` in a slab of depth `total`: $x = t / k$ solves
/// $(1 + x) = q (1 + T / k - x)$ for the ratio $q$ the coordinate names.
fn level_depth(coordinate: f64, total: f64) -> f64 {
    let q = ((2.0 * coordinate - 1.0) * knee_log(total)).exp();
    let x = (q * (1.0 + total / DEPTH_KNEE) - 1.0) / (1.0 + q);
    (x * DEPTH_KNEE).clamp(0.0, total)
}

/// `n` depths through a slab of optical depth `total`, spaced as the tables hold them.
fn spaced_depths(total: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|l| level_depth(l as f64 / (n - 1) as f64, total))
        .collect()
}

/// The sum of the azimuth's cosine series with coefficients `modes`.
fn cosine_series(modes: &[f64], azimuth: f64) -> f64 {
    modes
        .iter()
        .enumerate()
        .map(|(m, c)| c * (m as f64 * azimuth).cos())
        .sum()
}

fn sun_coordinate(mu: f64) -> f64 {
    (mu.clamp(0.0, 1.0).asin() / FRAC_PI_2).sqrt()
}

fn view_coordinate(mu: f64) -> f64 {
    mu.clamp(-1.0, 1.0).acos() / PI
}

/// The lower texel and the weight of the next along an axis of `n` texels.
fn axis(coordinate: f64, n: usize) -> (usize, f64) {
    let x = coordinate * (n - 1) as f64;
    let i = (x as usize).min(n - 2);
    (i, x - i as f64)
}

fn linear<const D: usize, const C: usize>(
    axes: [(usize, f64); D],
    texel: impl Fn([usize; D]) -> [f64; C],
) -> [f64; C] {
    let mut sum = [0.0; C];
    for corner in 0..1usize << D {
        let mut weight = 1.0;
        let index = std::array::from_fn(|d| {
            let (i, w) = axes[d];
            let upper = corner >> d & 1;
            weight *= if upper == 1 { w } else { 1.0 - w };
            i + upper
        });
        for (s, v) in sum.iter_mut().zip(texel(index)) {
            *s += weight * v;
        }
    }
    sum
}

#[cfg(test)]
mod tests;
