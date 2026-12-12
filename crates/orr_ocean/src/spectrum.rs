//! The wind-sea spectrum in f64: the dispersion relation, the variance density each cascade's
//! Fourier amplitudes are drawn from, and the integrals over it.
//!
//! The variance density over the wavenumber plane is
//! $\Phi(\mathbf{k}) = S(\omega)\,|d\omega/dk|\,D(\theta, \omega)/k$, where $S$ is the JONSWAP
//! frequency spectrum times the TMA depth factor, $\omega^2 = g k \tanh(k h)$, and $D$ is the
//! directional spread, which integrates to 1 over $\theta$. Its integral over the plane is the
//! variance of the surface height.

use std::f64::consts::{PI, TAU};

use orr::math::DVec2;

/// $\omega_p U / g$ of a fully developed Pierson-Moskowitz sea.
const PEAK: f64 = 0.87;
/// Phillips' constant of the Pierson-Moskowitz spectrum.
const ALPHA: f64 = 0.0081;
/// Directions the spread's integral over $\theta$ is summed at.
const SPREAD_SAMPLES: u32 = 512;
/// Entries of the table of the spread's integral over the swell exponent.
const SPREAD_TABLE: usize = 1024;
/// Log-spaced wavenumbers of the radial integrals.
const RADIAL_SAMPLES: u32 = 256;
/// Directions of the Stokes drift's integral.
const ANGULAR_SAMPLES: u32 = 128;

/// A sea state: the wind that raised it and the water it runs over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spectrum {
    /// Wind speed, m/s, above 0. The spectrum peaks at $\omega_p = 0.87\,g/U$.
    pub wind_speed: f32,
    /// Where the wind blows toward, rad from +x toward +z.
    pub wind_direction: f32,
    /// JONSWAP's peak enhancement $\gamma$, at least 1; 1 is Pierson-Moskowitz, 3.3 the
    /// JONSWAP mean.
    pub peak_enhancement: f32,
    /// The exponent $s \ge 0$ of the wind sea's spread $\cos^s$ over the half plane downwind.
    pub directional_spread: f32,
    /// Horvath's swell parameter $\xi$ in $[0, 1]$: above 0, long waves narrow into parallel
    /// trains by $|\cos(\theta/2)|^{2 s_\xi}$, $s_\xi = 16 \tanh(\omega_p/\omega)\,\xi^2$.
    pub swell: f32,
    /// Waves shorter than about this length, m, are damped by $e^{-k^2 l^2}$.
    pub small_wave_cutoff: f32,
    /// m/s², above 0.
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
            peak_enhancement: 3.3,
            directional_spread: 1.0,
            swell: 0.0,
            small_wave_cutoff: 0.012,
            gravity: 9.81,
            depth: 1000.0,
            amplitude: 1.0,
            seed: 1,
        }
    }
}

/// A [`Spectrum`] with what its density needs at every wavenumber computed once.
pub(crate) struct Density {
    s: Spectrum,
    omega_p: f64,
    /// One over the spread's integral over $\theta$ per swell exponent, from 0 to
    /// `16 swell^2` in even steps; one entry without swell.
    spread_norm: Vec<f64>,
}

impl Spectrum {
    pub(crate) fn check(&self) {
        assert!(
            self.wind_speed > 0.0 && self.gravity > 0.0 && self.depth > 0.0,
            "wind speed, gravity and depth are above 0"
        );
        assert!(
            self.peak_enhancement >= 1.0 && self.directional_spread >= 0.0,
            "the peak enhancement is at least 1 and the spread exponent at least 0"
        );
        assert!((0.0..=1.0).contains(&self.swell), "swell is in [0, 1]");
        assert!(
            self.small_wave_cutoff >= 0.0 && self.amplitude >= 0.0,
            "the small wave cutoff and the amplitude are at least 0"
        );
    }

    /// $\omega(k)$, rad/s, of waves of wavenumber `k` rad/m: $\omega^2 = g k \tanh(k h)$.
    pub fn omega(&self, k: f64) -> f64 {
        let (g, h) = (f64::from(self.gravity), f64::from(self.depth));
        (g * k * (k * h).tanh()).sqrt()
    }

    /// The group velocity $d\omega/dk$, m/s, at wavenumber `k` above 0.
    pub fn group_velocity(&self, k: f64) -> f64 {
        let (g, h) = (f64::from(self.gravity), f64::from(self.depth));
        let t = (k * h).tanh();
        g * (t + k * h * (1.0 - t * t)) / (2.0 * self.omega(k))
    }

    pub(crate) fn density(&self) -> Density {
        self.check();
        let omega_p = PEAK * f64::from(self.gravity) / f64::from(self.wind_speed);
        let top = self.swell_exponent_top();
        let entries = if top > 0.0 { SPREAD_TABLE } else { 1 };
        let spread_norm = (0..entries)
            .map(|i| {
                let e = top * i as f64 / (entries.max(2) - 1) as f64;
                let sum: f64 = (0..SPREAD_SAMPLES)
                    .map(|j| {
                        let t = -PI + (f64::from(j) + 0.5) * TAU / f64::from(SPREAD_SAMPLES);
                        self.spread_shape(t, e)
                    })
                    .sum();
                f64::from(SPREAD_SAMPLES) / (sum * TAU)
            })
            .collect();
        Density {
            s: *self,
            omega_p,
            spread_norm,
        }
    }

    /// The largest swell exponent $2 s_\xi$'s half, reached by the longest waves.
    fn swell_exponent_top(&self) -> f64 {
        16.0 * f64::from(self.swell).powi(2)
    }

    /// The spread before normalization at `t` rad from the wind, for swell exponent `e`.
    fn spread_shape(&self, t: f64, e: f64) -> f64 {
        let c = t.cos();
        if c <= 0.0 {
            return 0.0;
        }
        c.powf(f64::from(self.directional_spread)) * (0.5 * t).cos().abs().powf(2.0 * e)
    }
}

impl Density {
    /// The frequency spectrum $S(\omega)$, m² s: JONSWAP times the TMA depth factor
    /// (Kitaigorodskii's, in Thompson and Vincent's fit).
    fn frequency(&self, omega: f64) -> f64 {
        let (g, h) = (f64::from(self.s.gravity), f64::from(self.s.depth));
        let p = self.omega_p;
        let pm = ALPHA * g * g / omega.powi(5) * (-1.25 * (p / omega).powi(4)).exp();
        let sigma = if omega <= p { 0.07 } else { 0.09 };
        let r = (-(omega - p).powi(2) / (2.0 * sigma * sigma * p * p)).exp();
        let wh = omega * (h / g).sqrt();
        let tma = if wh <= 1.0 {
            0.5 * wh * wh
        } else if wh < 2.0 {
            1.0 - 0.5 * (2.0 - wh).powi(2)
        } else {
            1.0
        };
        pm * f64::from(self.s.peak_enhancement).powf(r) * tma
    }

    /// The swell exponent $s_\xi$ at `omega` and one over the spread's integral there.
    fn spread_at(&self, omega: f64) -> (f64, f64) {
        let top = self.s.swell_exponent_top();
        if top == 0.0 {
            return (0.0, self.spread_norm[0]);
        }
        let e = top * (self.omega_p / omega).tanh();
        let x = e / top * (SPREAD_TABLE - 1) as f64;
        let i = (x as usize).min(SPREAD_TABLE - 2);
        let f = x - i as f64;
        let n = self.spread_norm[i] * (1.0 - f) + self.spread_norm[i + 1] * f;
        (e, n)
    }

    /// $S(\omega)\,|d\omega/dk|$ with the small wave damping at wavenumber `k` above 0:
    /// the variance density over $k$ alone, m³.
    fn radial(&self, k: f64) -> f64 {
        let l = f64::from(self.s.small_wave_cutoff);
        self.frequency(self.s.omega(k))
            * self.s.group_velocity(k)
            * (-k * k * l * l).exp()
            * f64::from(self.s.amplitude).powi(2)
    }

    /// $\Phi(\mathbf{k})$, m⁴, at a wavenumber other than 0.
    pub(crate) fn at(&self, k: DVec2) -> f64 {
        let len = k.length();
        let (e, norm) = self.spread_at(self.s.omega(len));
        let from_wind = k.y.atan2(k.x) - f64::from(self.s.wind_direction);
        let t = from_wind.sin().atan2(from_wind.cos());
        self.radial(len) * self.s.spread_shape(t, e) * norm / len
    }

    /// The integral of `f(k) radial(k)` over wavenumbers from `lo` to `hi`.
    fn integrate(&self, [lo, hi]: [f64; 2], f: impl Fn(f64) -> f64) -> f64 {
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

    pub(crate) fn seed(&self) -> u32 {
        self.s.seed
    }

    pub(crate) fn omega(&self, k: f64) -> f64 {
        self.s.omega(k)
    }

    /// How far a wave of wavenumber `k` moves the surface sideways over how far it lifts it:
    /// $\coth(k h)$, 1 in deep water, where the orbits are circles.
    pub(crate) fn orbit(&self, k: f64) -> f64 {
        1.0 / (k * f64::from(self.s.depth)).tanh()
    }

    /// The variance of the horizontal displacement, m² along x and z together, of waves with
    /// wavenumbers in `band`.
    pub(crate) fn horizontal_variance(&self, band: [f64; 2]) -> f64 {
        self.integrate(band, |k| self.orbit(k).powi(2))
    }

    /// The variance of the surface height, m², of waves with wavenumbers in `band`.
    pub(crate) fn height_variance(&self, band: [f64; 2]) -> f64 {
        self.integrate(band, |_| 1.0)
    }

    /// The mean square slope $\int k^2 \Phi\,d^2k$ of waves with wavenumbers in `band`, along
    /// x and z together.
    pub(crate) fn slope_variance(&self, band: [f64; 2]) -> f64 {
        self.integrate(band, |k| k * k)
    }

    /// The surface Stokes drift, m/s along x and z, of waves with wavenumbers in `band`:
    /// $\int 2 \omega k\,F(kh)\,\Phi\,\hat{\mathbf{k}}\,d^2k$ with
    /// $F = \cosh(2kh)/(2 \sinh^2(kh))$, 1 in deep water.
    pub(crate) fn stokes_drift(&self, band: [f64; 2]) -> DVec2 {
        let h = f64::from(self.s.depth);
        let wind = f64::from(self.s.wind_direction);
        let step = TAU / f64::from(ANGULAR_SAMPLES);
        // The spread is even about the wind, so the drift runs along it.
        let along = self.integrate(band, |k| {
            let omega = self.s.omega(k);
            let (e, norm) = self.spread_at(omega);
            let lobe: f64 = (0..ANGULAR_SAMPLES)
                .map(|j| {
                    let t = -PI + (f64::from(j) + 0.5) * step;
                    t.cos() * self.s.spread_shape(t, e)
                })
                .sum();
            // cosh(2x) / (2 sinh^2 x) by tanh, which stays finite where cosh overflows.
            let t = (k * h).tanh();
            let depth = (1.0 + t * t) / (2.0 * t * t);
            2.0 * omega * k * depth * lobe * step * norm
        });
        DVec2::new(wind.cos(), wind.sin()) * along
    }
}

/// Two independent standard normal draws for cell `index` of the sequence `seed` names.
pub(crate) fn gaussian_pair(seed: u32, index: u32) -> DVec2 {
    let a = pcg(pcg(index) ^ seed);
    let b = pcg(a);
    // (0, 1], so the log is finite.
    let u = (f64::from(a) + 1.0) / 4_294_967_296.0;
    let r = (-2.0 * u.ln()).sqrt();
    let t = TAU * f64::from(b) / 4_294_967_296.0;
    DVec2::new(r * t.cos(), r * t.sin())
}

/// PCG hash (Jarzynski and Olano 2020), as `orr_shaders.random`'s.
pub(crate) fn pcg(v: u32) -> u32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_density_integrates_to_the_frequency_spectrum() {
        // Summed over a polar grid, the density over the plane gives the radial integral back,
        // with and without swell: the spread integrates to 1.
        for swell in [0.0, 0.6] {
            let s = Spectrum {
                swell,
                wind_direction: 0.7,
                directional_spread: 3.0,
                ..Spectrum::default()
            };
            let d = s.density();
            let band = [0.01f64, 20.0];
            let (radial, angular) = (400u32, 720u32);
            let step = (band[1] / band[0]).ln() / f64::from(radial);
            let mut sum = 0.0;
            for i in 0..radial {
                let k = band[0] * ((f64::from(i) + 0.5) * step).exp();
                for j in 0..angular {
                    let t = (f64::from(j) + 0.5) * TAU / f64::from(angular);
                    sum += d.at(DVec2::new(t.cos(), t.sin()) * k) * k * k * step * TAU
                        / f64::from(angular);
                }
            }
            let want = d.height_variance(band);
            assert!((sum / want - 1.0).abs() < 2e-3, "{swell}: {sum} {want}");
        }
    }

    #[test]
    fn a_developed_sea_has_the_pierson_moskowitz_wave_height() {
        // Pierson-Moskowitz: significant wave height 4 sqrt(m0) = 0.21 U^2 / g at 19.5 m,
        // about 2.1 m at 10 m/s, for gamma 1 in deep water.
        let s = Spectrum {
            peak_enhancement: 1.0,
            small_wave_cutoff: 0.0,
            ..Spectrum::default()
        };
        let h = 4.0 * s.density().height_variance([1e-4, 1e3]).sqrt();
        assert!((1.9..2.4).contains(&h), "{h}");
    }

    #[test]
    fn the_drift_follows_the_wind_at_a_percent_of_its_speed() {
        let s = Spectrum {
            wind_direction: 0.7,
            ..Spectrum::default()
        };
        let d = s.density().stokes_drift([1e-3, 50.0]);
        assert!((d.y.atan2(d.x) - 0.7).abs() < 1e-9);
        let ratio = d.length() / f64::from(s.wind_speed);
        assert!((0.005..0.03).contains(&ratio), "{ratio}");
    }
}
