//! The wind-sea spectrum in f64: the dispersion relation, the variance density each cascade's
//! Fourier amplitudes are drawn from, and the integrals over it.
//!
//! The variance density over the wavenumber plane is
//! $\Phi(\mathbf{k}) = S(k)\,D(\theta, k)/k$, where $S$ is the omnidirectional spectrum of
//! Elfouhaily et al.'s [A unified directional spectrum for long and short wind-driven
//! waves](https://doi.org/10.1029/97JC00467) (1997) times the TMA depth factor, and $D$ is the
//! directional spread, which integrates to 1 over $\theta$. Its integral over the plane is the
//! variance of the surface height, and that of $k^2 \Phi$ the mean square slope.

use std::f64::consts::{LN_2, PI, TAU};

use orr_math::DVec2;

use crate::{Error, Result};

/// The wavenumber, rad/m, at which gravity and surface tension restore a wave alike.
const CAPILLARY: f64 = 370.0;
/// Directions the spread's integral over $\theta$ is summed at.
const SPREAD_SAMPLES: u32 = 512;
/// Entries of the table of the spread's integral over the wavenumber, evenly spaced in its log.
const SPREAD_TABLE: usize = 512;
/// Log-spaced wavenumbers of the radial integrals.
const RADIAL_SAMPLES: u32 = 512;
/// Directions of the Stokes drift's integral.
const ANGULAR_SAMPLES: u32 = 128;
/// The wavenumbers that hold the spectrum: from this share of the peak's, below which less than
/// $e^{-100}$ of it is left, to this many times [`CAPILLARY`], past which viscosity leaves as
/// little.
const HELD: [f64; 2] = [1.0 / 9.0, 21.0];

/// A sea state: the wind that raised it and the water it runs over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spectrum {
    /// Wind speed 10 m above the water, m/s, above 0.
    pub wind_speed: f32,
    /// Where the wind blows toward, rad from +x toward +z.
    pub wind_direction: f32,
    /// How young the sea is: the wind's speed over that of the waves at the spectrum's peak, from
    /// 0.84, a sea that a steady wind has fully raised, to 5, one it has just begun to. The
    /// spectrum peaks at the wavenumber $g\,(\mathit{youth}/U)^2$.
    pub youth: f32,
    /// Horvath's swell parameter $\xi$ in $[0, 1]$: above 0, long waves narrow into parallel
    /// trains by $|\cos(\theta/2)|^{2 s_\xi}$, $s_\xi = 16 \tanh(\omega_p/\omega)\,\xi^2$.
    pub swell: f32,
    /// m/s².
    pub gravity: f32,
    /// Mean water depth, m, above 0. Past about half the longest wavelength the sea is deep.
    pub depth: f32,
    /// Scales every wave's amplitude; 1 is the sea the wind raises.
    pub amplitude: f32,
    /// Seeds the waves' phases and amplitudes.
    pub seed: u32,
}

impl Default for Spectrum {
    fn default() -> Self {
        Self {
            wind_speed: 10.0,
            wind_direction: 0.0,
            youth: 0.84,
            swell: 0.0,
            gravity: 9.81,
            depth: 1000.0,
            amplitude: 1.0,
            seed: 1,
        }
    }
}

/// A [`Spectrum`] with what its density needs at every wavenumber computed once.
#[derive(Clone, Debug)]
pub(super) struct Density {
    s: Spectrum,
    /// The peak's wavenumber, rad/m, angular frequency, rad/s, and phase speed, m/s, in deep
    /// water.
    k_p: f64,
    omega_p: f64,
    c_p: f64,
    /// The least phase speed of any wave, m/s, at [`CAPILLARY`].
    c_m: f64,
    /// The wind's friction velocity over `c_m`.
    friction: f64,
    /// One over the spread's integral over $\theta$, per wavenumber of the table.
    spread_norm: Vec<f64>,
}

impl Spectrum {
    pub(super) fn check(&self) -> Result<()> {
        let above = [self.wind_speed, self.gravity, self.depth];
        if !above.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(Error::Input(
                "a sea's wind speed, gravity and depth are above 0",
            ));
        }
        if !(0.84..=5.0).contains(&self.youth) {
            return Err(Error::Input("a sea's youth is from 0.84 to 5"));
        }
        if !(0.0..=1.0).contains(&self.swell) {
            return Err(Error::Input("a sea's swell is from 0 to 1"));
        }
        if !(self.amplitude.is_finite() && self.amplitude >= 0.0) {
            return Err(Error::Input("a sea's amplitude is at least 0"));
        }
        Ok(())
    }

    /// $\omega(k)$, rad/s, of waves of wavenumber `k` rad/m under gravity and surface tension:
    /// $\omega^2 = g k\,(1 + (k/370)^2) \tanh(k h)$.
    pub fn omega(&self, k: f64) -> f64 {
        let (g, h) = (f64::from(self.gravity), f64::from(self.depth));
        (g * k * (1.0 + (k / CAPILLARY).powi(2)) * (k * h).tanh()).sqrt()
    }

    /// The TMA depth factor of waves of wavenumber `k`: their variance here over that in deep
    /// water, Kitaigorodskii's in Thompson and Vincent's fit.
    pub(super) fn depth_factor(&self, k: f64) -> f64 {
        let wh = self.omega(k) * f64::from(self.depth / self.gravity).sqrt();
        if wh <= 1.0 {
            0.5 * wh * wh
        } else if wh < 2.0 {
            1.0 - 0.5 * (2.0 - wh).powi(2)
        } else {
            1.0
        }
    }

    pub(super) fn density(&self) -> Density {
        let g = f64::from(self.gravity);
        let u = f64::from(self.wind_speed);
        let k_p = g * (f64::from(self.youth) / u).powi(2);
        let omega_p = (g * k_p * (1.0 + (k_p / CAPILLARY).powi(2))).sqrt();
        let c_m = (2.0 * g / CAPILLARY).sqrt();
        let mut d = Density {
            s: *self,
            k_p,
            omega_p,
            c_p: omega_p / k_p,
            c_m,
            // Wu's drag coefficient (1982).
            friction: u * ((0.8 + 0.065 * u) * 1e-3).sqrt() / c_m,
            spread_norm: Vec::new(),
        };
        let [lo, hi] = d.whole();
        d.spread_norm = (0..SPREAD_TABLE)
            .map(|i| {
                let k = lo * (hi / lo).powf(i as f64 / (SPREAD_TABLE - 1) as f64);
                let sum: f64 = (0..SPREAD_SAMPLES)
                    .map(|j| {
                        let t = -PI + (f64::from(j) + 0.5) * TAU / f64::from(SPREAD_SAMPLES);
                        d.spread_shape(t, k)
                    })
                    .sum();
                f64::from(SPREAD_SAMPLES) / (sum * TAU)
            })
            .collect();
        d
    }
}

impl Density {
    /// The phase speed, m/s, of waves of wavenumber `k` in deep water.
    fn speed(&self, k: f64) -> f64 {
        let g = f64::from(self.s.gravity);
        (g / k * (1.0 + (k / CAPILLARY).powi(2))).sqrt()
    }

    /// The wavenumbers that hold the whole spectrum, rad/m.
    pub(super) fn whole(&self) -> [f64; 2] {
        [HELD[0] * self.k_p, HELD[1] * CAPILLARY]
    }

    /// The spread before normalization at `t` rad from the wind, at wavenumber `k`: the waves
    /// that run with the wind of the paper's even spread, times Horvath's swell.
    fn spread_shape(&self, t: f64, k: f64) -> f64 {
        if t.cos() <= 0.0 {
            return 0.0;
        }
        let c = self.speed(k);
        let delta = (LN_2 / 4.0
            + 4.0 * (c / self.c_p).powf(2.5)
            + 0.13 * self.friction * (self.c_m / c).powf(2.5))
        .tanh();
        let swell =
            16.0 * (self.omega_p / self.s.omega(k)).tanh() * f64::from(self.s.swell).powi(2);
        (1.0 + delta * (2.0 * t).cos()) * (0.5 * t).cos().powf(2.0 * swell)
    }

    /// The spread at `t` rad from the wind, at wavenumber `k`.
    fn spread(&self, t: f64, k: f64) -> f64 {
        let [lo, hi] = self.whole();
        let x = (k / lo).ln() / (hi / lo).ln() * (SPREAD_TABLE - 1) as f64;
        let x = x.clamp(0.0, (SPREAD_TABLE - 1) as f64);
        let i = (x as usize).min(SPREAD_TABLE - 2);
        let f = x - i as f64;
        self.spread_shape(t, k) * (self.spread_norm[i] * (1.0 - f) + self.spread_norm[i + 1] * f)
    }

    /// The variance density over $k$ alone, m³, at wavenumber `k` above 0:
    /// $S = k^{-3} (B_l + B_h)$ times the TMA depth factor.
    fn radial(&self, k: f64) -> f64 {
        let youth = f64::from(self.s.youth);
        let c = self.speed(k);
        let ratio = (k / self.k_p).sqrt();
        let gamma = if youth < 1.0 {
            1.7
        } else {
            1.7 + 6.0 * youth.log10()
        };
        let sigma = 0.08 * (1.0 + 4.0 * youth.powi(-3));
        let peak = (-1.25 * (self.k_p / k).powi(2)).exp()
            * gamma.powf((-(ratio - 1.0).powi(2) / (2.0 * sigma * sigma)).exp());
        let long = 0.5 * 6e-3 * youth.sqrt() * self.c_p / c
            * (-youth / 10f64.sqrt() * (ratio - 1.0)).exp();
        // Below a friction velocity of c_m / e the fit is negative: the wind raises no ripples.
        let growth = if self.friction < 1.0 { 1.0 } else { 3.0 };
        let alpha = 1e-2 * (1.0 + growth * self.friction.ln()).max(0.0);
        let short = 0.5 * alpha * self.c_m / c * (-0.25 * (k / CAPILLARY - 1.0).powi(2)).exp();
        let tma = self.s.depth_factor(k);
        // The paper's equation 41 leaves the peak's shape off the short waves, whose elevation
        // then has no bound as k goes to 0; with it they start at the peak as the long ones do.
        (long + short) * peak / k.powi(3) * tma * f64::from(self.s.amplitude).powi(2)
    }

    /// $\Phi(\mathbf{k})$, m⁴, at a wavenumber other than 0.
    pub(super) fn at(&self, k: DVec2) -> f64 {
        let len = k.length();
        let from_wind = k.y.atan2(k.x) - f64::from(self.s.wind_direction);
        let t = from_wind.sin().atan2(from_wind.cos());
        self.radial(len) * self.spread(t, len) / len
    }

    /// The integral of `f(k) radial(k)` over wavenumbers from `lo` to `hi`.
    fn integrate(&self, [lo, hi]: [f64; 2], f: impl Fn(f64) -> f64) -> f64 {
        let whole = self.whole();
        let (lo, hi) = (lo.max(whole[0]), hi.min(whole[1]));
        if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
            return 0.0;
        }
        let step = (hi / lo).ln() / f64::from(RADIAL_SAMPLES);
        (0..RADIAL_SAMPLES)
            .map(|i| {
                let k = lo * ((f64::from(i) + 0.5) * step).exp();
                f(k) * self.radial(k) * k * step
            })
            .sum()
    }

    /// The integral over $\theta$ of `f` of the angle from the wind times the spread at `k`.
    fn around(&self, k: f64, f: impl Fn(f64) -> f64) -> f64 {
        let step = TAU / f64::from(ANGULAR_SAMPLES);
        (0..ANGULAR_SAMPLES)
            .map(|j| {
                let t = -PI + (f64::from(j) + 0.5) * step;
                f(t) * self.spread(t, k) * step
            })
            .sum()
    }

    pub(super) fn seed(&self) -> u32 {
        self.s.seed
    }

    pub(super) fn omega(&self, k: f64) -> f64 {
        self.s.omega(k)
    }

    /// How far a wave of wavenumber `k` moves the surface sideways over how far it lifts it:
    /// $\coth(k h)$, 1 in deep water, where the orbits are circles.
    pub(super) fn orbit(&self, k: f64) -> f64 {
        1.0 / (k * f64::from(self.s.depth)).tanh()
    }

    /// The variance of the horizontal displacement, m² along x and z together, of waves with
    /// wavenumbers in `band`.
    pub(super) fn horizontal_variance(&self, band: [f64; 2]) -> f64 {
        self.integrate(band, |k| self.orbit(k).powi(2))
    }

    /// The variance of the surface height, m², of waves with wavenumbers in `band`.
    pub(super) fn height_variance(&self, band: [f64; 2]) -> f64 {
        self.integrate(band, |_| 1.0)
    }

    /// The variance, m², of how far the water of waves with wavenumbers in `band` lies from what
    /// segments `length` m long draw of it, `choppiness` scaling the horizontal displacement: a wave
    /// of amplitude $a$ bends over them by $a (k l)^2 / 8$, and one too short for them is lost.
    pub(super) fn stray_variance(&self, band: [f64; 2], length: f64, choppiness: f64) -> f64 {
        self.integrate(band, |k| {
            let off = ((k * length).powi(2) / 8.0).min(1.0);
            off * off * (1.0 + (choppiness * self.orbit(k)).powi(2))
        })
    }

    /// The slope variances of waves with wavenumbers in `band` along the wind and across it.
    pub(super) fn slope_variances(&self, band: [f64; 2]) -> DVec2 {
        let along = self.integrate(band, |k| k * k * self.around(k, |t| t.cos().powi(2)));
        let total = self.integrate(band, |k| k * k);
        DVec2::new(along, total - along)
    }

    /// The surface Stokes drift, m/s along x and z, of waves with wavenumbers in `band`:
    /// $\int 2 \omega k\,F(kh)\,\Phi\,\hat{\mathbf{k}}\,d^2k$ with
    /// $F = \cosh(2kh)/(2 \sinh^2(kh))$, 1 in deep water.
    pub(super) fn stokes_drift(&self, band: [f64; 2]) -> DVec2 {
        let h = f64::from(self.s.depth);
        let wind = f64::from(self.s.wind_direction);
        // The spread is even about the wind, so the drift runs along it.
        let along = self.integrate(band, |k| {
            // cosh(2x) / (2 sinh^2 x) by tanh, which stays finite where cosh overflows.
            let t = (k * h).tanh();
            let depth = (1.0 + t * t) / (2.0 * t * t);
            2.0 * self.s.omega(k) * k * depth * self.around(k, f64::cos)
        });
        DVec2::new(wind.cos(), wind.sin()) * along
    }
}

/// Two independent standard normal draws for cell `index` of the sequence `seed` names.
pub(super) fn gaussian_pair(seed: u32, index: u32) -> DVec2 {
    let a = pcg(pcg(index) ^ seed);
    let b = pcg(a);
    // (0, 1], so the log is finite.
    let u = (f64::from(a) + 1.0) / 4_294_967_296.0;
    let r = (-2.0 * u.ln()).sqrt();
    let t = TAU * f64::from(b) / 4_294_967_296.0;
    DVec2::new(r * t.cos(), r * t.sin())
}

/// PCG hash (Jarzynski and Olano 2020), as `orr_shaders.random`'s.
pub(super) fn pcg(v: u32) -> u32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sea(wind_speed: f32) -> Density {
        Spectrum {
            wind_speed,
            ..Spectrum::default()
        }
        .density()
    }

    #[test]
    fn the_density_integrates_to_the_radial_spectrum() {
        // Summed over a polar grid, the density over the plane gives the radial integral back,
        // with and without swell: the spread integrates to 1.
        for swell in [0.0, 0.6] {
            let s = Spectrum {
                swell,
                wind_direction: 0.7,
                ..Spectrum::default()
            };
            let d = s.density();
            let band = [0.01f64, 2000.0];
            let (radial, angular) = (400u32, 720u32);
            let step = (band[1] / band[0]).ln() / f64::from(radial);
            let (mut height, mut slope) = (0.0, 0.0);
            for i in 0..radial {
                let k = band[0] * ((f64::from(i) + 0.5) * step).exp();
                for j in 0..angular {
                    let t = (f64::from(j) + 0.5) * TAU / f64::from(angular);
                    let v = d.at(DVec2::new(t.cos(), t.sin()) * k) * k * k * step * TAU
                        / f64::from(angular);
                    height += v;
                    slope += k * k * v;
                }
            }
            for (sum, want) in [
                (height, d.height_variance(band)),
                (slope, d.slope_variances(band).element_sum()),
            ] {
                assert!((sum / want - 1.0).abs() < 2e-3, "{swell}: {sum} {want}");
            }
        }
    }

    #[test]
    fn slopes_vary_as_the_sun_glitter_shows() {
        // Percent, along the wind and across it: Cox and Munk's fit to photographs of the
        // glitter (1954), 0.316 U and 0.3 + 0.192 U by the wind at 12.5 m, stated to 0.4 for
        // their sum, and Guerin et al.'s retrieval from IASI (2023, table 1) by the wind at 10 m.
        for (u, iasi) in [
            (5.0, [1.46, 1.28]),
            (7.0, [2.09, 1.62]),
            (10.0, [3.23, 2.20]),
            (12.0, [3.98, 2.72]),
            (15.0, [4.86, 3.36]),
        ] {
            let d = sea(u);
            let got = 100.0 * d.slope_variances(d.whole());
            let u = f64::from(u);
            let mast = u * (1.0 + 2.5 * ((0.8 + 0.065 * u) * 1e-3f64).sqrt() * 1.25f64.ln());
            let cox_munk = DVec2::new(0.316 * mast, 0.3 + 0.192 * mast);
            for (name, want) in [("Cox-Munk", cox_munk), ("IASI", DVec2::from(iasi))] {
                let sum = got.element_sum() - want.element_sum();
                assert!(sum.abs() < 0.8, "{name} at {u} m/s: {got}, want {want}");
                let off = (got / want - 1.0).abs().max_element();
                assert!(off < 0.32, "{name} at {u} m/s: {got}, want {want}");
            }
        }
    }

    #[test]
    fn a_developed_sea_has_the_pierson_moskowitz_wave_height() {
        // Significant wave height 0.24 U^2 / g.
        for u in [7.0, 12.0, 20.0] {
            let d = sea(u);
            let h = 4.0 * d.height_variance(d.whole()).sqrt();
            let want = 0.24 * f64::from(u * u) / 9.81;
            assert!((h / want - 1.0).abs() < 0.12, "{h} {want}");
        }
    }

    #[test]
    fn the_drift_is_about_a_percent_of_the_wind_speed() {
        let ratio = sea(10.0).stokes_drift([1e-3, 50.0]).length() / 10.0;
        assert!((0.005..0.03).contains(&ratio), "{ratio}");
    }
}
