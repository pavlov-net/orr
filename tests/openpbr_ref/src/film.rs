//! The OpenPBR spec's thin film, built on adobe's reference: its reflectance averaged over the
//! spectrum, and its layering over an opaque dielectric base.
//!
//! OpenPBR recommends that an RGB renderer integrate the film's reflectance over the spectrum, as
//! Belcour and Barla do. adobe/openpbr-bsdf evaluates it at one wavelength per channel, whose
//! colors swing too far once the fringes are narrower than a channel. [`Spectral`] prepares
//! adobe's BSDF, its diffuse layered by the view alone ([`ViewLayered`]), at [`WAVELENGTHS`]
//! wavelengths and averages it over each channel's color matching function (the CIE 1931 observer
//! in linear Rec.2020, each with unit area).
//!
//! The spec layers the dielectric's specular reflection over the diffuse base by albedo scaling:
//! the base takes one minus the specular layer's directional albedo from the view, and its white
//! furnace holds whatever the film ("White furnace testing"). adobe/openpbr-bsdf puts the film's
//! reflectance on the specular lobe but scales the diffuse by the plain dielectric's complement
//! from its tables, so a film that reflects less than the bare dielectric loses energy and one
//! that reflects more gains it.
//!
//! [`FilmLayered`] is [`Spectral`] with that one weight replaced, so that the film only moves
//! energy between the specular layer and the base, as the spec says a non-absorbing film does:
//! the diffuse is scaled by (D + S_plain - S_film) / D per channel, where S_film and S_plain are
//! the specular albedo with the film and without it, and D the diffuse albedo [`ViewLayered`]
//! gives a white base under the plain dielectric, each integrated from its lobes by quasi-Monte
//! Carlo at [`SAMPLES`] directions, or [`FILM_SAMPLES`] with the film. A white base then reflects
//! what the plain dielectric does, 1 in the furnace, and everything else is [`ViewLayered`]'s.

use orr_color::{CIE_1931_CMF, CIE_1931_CMF_FIRST_NM, CIE_1931_CMF_STEP_NM, RgbPrimaries};
use orr_math::DVec3;

use crate::layering::ViewLayered;
use crate::{Bsdf, Eval, Inputs, Lobe, Sample, V3};

/// Directions each albedo is integrated over.
pub const SAMPLES: usize = 1 << 17;

/// Directions the albedo with the film is integrated over: each evaluates [`WAVELENGTHS`] BSDFs.
pub const FILM_SAMPLES: usize = 1 << 13;

/// Wavelengths the film is averaged over, evenly spaced in wavenumber over the color matching
/// functions' 360 to 830 nm. The trapezoid rule over them stays within 0.005 of the color
/// matching functions' transform out to an optical path difference of 10 um, the third order of a
/// 3.3 um one.
pub const WAVELENGTHS: usize = 32;

/// The color matching functions' last wavelength, nm.
pub const CMF_LAST_NM: f64 =
    CIE_1931_CMF_FIRST_NM + CIE_1931_CMF_STEP_NM * (CIE_1931_CMF.len() - 1) as f64;

/// The CIE 1931 color matching functions in linear Rec.2020 at `nm`, from 360 to 830 nm: the table
/// interpolated linearly.
pub fn rec2020_cmf(nm: f64) -> DVec3 {
    let x = ((nm - CIE_1931_CMF_FIRST_NM) / CIE_1931_CMF_STEP_NM)
        .clamp(0.0, (CIE_1931_CMF.len() - 1) as f64);
    let j = (x.floor() as usize).min(CIE_1931_CMF.len() - 2);
    let t = x - j as f64;
    let xyz = DVec3::from(CIE_1931_CMF[j]) * (1.0 - t) + DVec3::from(CIE_1931_CMF[j + 1]) * t;
    RgbPrimaries::REC2020.xyz_to_rgb() * xyz
}

/// The wavelengths in nm, and each one's weight per channel: the color matching function times
/// the trapezoid rule's weight in wavenumber (d lambda = lambda^2 d sigma), normalized per channel.
fn wavelength_weights() -> [(f32, V3); WAVELENGTHS] {
    let (lo, hi) = (1.0 / CMF_LAST_NM, 1.0 / CIE_1931_CMF_FIRST_NM);
    let points: Vec<(f64, [f64; 3])> = (0..WAVELENGTHS)
        .map(|k| {
            let sigma = lo + (hi - lo) * k as f64 / (WAVELENGTHS - 1) as f64;
            let nm = 1.0 / sigma;
            let rgb = rec2020_cmf(nm);
            let end = if k == 0 || k == WAVELENGTHS - 1 {
                0.5
            } else {
                1.0
            };
            (nm, [rgb.x, rgb.y, rgb.z].map(|v| v * nm * nm * end))
        })
        .collect();
    let area = [0, 1, 2].map(|c| points.iter().map(|p| p.1[c]).sum::<f64>());
    std::array::from_fn(|k| {
        let (nm, w) = points[k];
        (nm as f32, [0, 1, 2].map(|c| (w[c] / area[c]) as f32))
    })
}

/// adobe's reference, its diffuse layered as the spec's non-reciprocal form ([`ViewLayered`]),
/// with a thin film's reflectance averaged over each channel's color matching function.
pub struct Spectral {
    rgb: ViewLayered,
    /// At each of [`wavelength_weights`]' wavelengths, every channel at it.
    runs: Vec<ViewLayered>,
    weights: [(f32, V3); WAVELENGTHS],
    film: bool,
}

impl Spectral {
    pub fn new() -> Self {
        Self {
            rgb: ViewLayered::new(),
            runs: (0..WAVELENGTHS).map(|_| ViewLayered::new()).collect(),
            weights: wavelength_weights(),
            film: false,
        }
    }
}

impl Spectral {
    /// Scales the prepared metal's multiple-scattering lobe by `k` per channel, at every
    /// wavelength.
    pub fn scale_metal_multiple_scattering(&mut self, k: V3) {
        self.rgb.scale_metal_multiple_scattering(k);
        if self.film {
            for run in &mut self.runs {
                run.scale_metal_multiple_scattering(k);
            }
        }
    }

    /// Scales what the prepared coat passes to the layers under it by `k` per channel, at
    /// every wavelength.
    pub fn scale_coat_base(&mut self, k: V3) {
        self.rgb.scale_coat_base(k);
        if self.film {
            for run in &mut self.runs {
                run.scale_coat_base(k);
            }
        }
    }
}

impl Default for Spectral {
    fn default() -> Self {
        Self::new()
    }
}

impl Bsdf for Spectral {
    fn prepare(&mut self, inputs: &Inputs, view: V3) {
        self.rgb.prepare(inputs, view);
        self.film = inputs.thin_film_weight > 0.0;
        if self.film {
            // Each run moves every wavelength adobe reads, the dispersed IORs' too, which adobe
            // applies on these terms.
            assert!(
                !(inputs.transmission_dispersion_scale > 0.0
                    && inputs.transmission_dispersion_abbe_number > 0.0
                    && inputs.base_metalness < 1.0),
                "Spectral averages a film without dispersion: {inputs:?}"
            );
            for (run, &(nm, _)) in self.runs.iter_mut().zip(&self.weights) {
                run.prepare_at(inputs, view, nm, &self.rgb);
            }
        }
    }

    fn eval(&self, wi: V3) -> Eval {
        if !self.film {
            return self.rgb.eval(wi);
        }
        let mut e = Eval {
            diffuse: [0.0; 3],
            specular: [0.0; 3],
        };
        for (run, (_, w)) in self.runs.iter().zip(&self.weights) {
            let r = run.eval(wi);
            for c in 0..3 {
                e.diffuse[c] += w[c] * r.diffuse[c];
                e.specular[c] += w[c] * r.specular[c];
            }
        }
        e
    }

    fn pdf(&self, wi: V3) -> f32 {
        self.rgb.pdf(wi)
    }

    /// adobe's sample at its own wavelengths, reweighted by the ratio of the averaged BSDF to
    /// adobe's there: only the film's reflectance differs between them, and adobe's weight is
    /// steadier than eval over pdf on its near-delta lobes.
    fn sample(&self, u: V3) -> Option<Sample> {
        let mut s = self.rgb.sample(u)?;
        if !self.film {
            return Some(s);
        }
        assert!(
            !s.lobe.is(Lobe::SPECULAR),
            "adobe's reference has no delta lobes to average"
        );
        let rgb = self.rgb.eval(s.wi).total();
        let spectral = self.eval(s.wi).total();
        for c in 0..3 {
            s.weight[c] = if rgb[c] > 0.0 {
                s.weight[c] * spectral[c] / rgb[c]
            } else {
                spectral[c] / s.pdf
            };
        }
        Some(s)
    }
}

/// [`Spectral`] with the diffuse under a thin film weighted as the spec layers it. Takes
/// materials whose film lies over an opaque dielectric or a full metal: no coat, fuzz,
/// transmission or subsurface, metalness 0 or 1.
pub struct FilmLayered {
    film: Spectral,
    /// Prepared for the albedos it integrates, with the film and without it.
    scratch: Spectral,
    plain: ViewLayered,
    scale: V3,
}

impl FilmLayered {
    pub fn new() -> Self {
        Self {
            film: Spectral::new(),
            scratch: Spectral::new(),
            plain: ViewLayered::new(),
            scale: [1.0; 3],
        }
    }
}

impl Default for FilmLayered {
    fn default() -> Self {
        Self::new()
    }
}

/// The directional albedo of the diffuse lobes and of the rest of `bsdf`, prepared, from
/// `samples` draws of Roberts' R3 sequence, whose even spread keeps lobe selection from adding
/// the noise random numbers would.
fn albedo_by_kind(bsdf: &dyn Bsdf, samples: usize) -> [[f64; 3]; 2] {
    // Roberts' constant for three dimensions, the real root of x^4 = x + 1, and its powers.
    const PHI3: f64 = 1.220_744_084_605_759_5;
    let step = [1.0 / PHI3, 1.0 / (PHI3 * PHI3), 1.0 / (PHI3 * PHI3 * PHI3)];
    let mut sum = [[0.0f64; 3]; 2];
    for i in 0..samples {
        let u = step.map(|a| ((0.5 + a * i as f64).fract() as f32).min(1.0 - f32::EPSILON / 2.0));
        let Some(s) = bsdf.sample(u) else { continue };
        // The diffuse part by eval over pdf and the rest as what remains of the weight: eval over
        // pdf is unstable on adobe's near-delta glossy lobes, and the diffuse lobes are smooth.
        let diffuse = if s.lobe.is(Lobe::SPECULAR) {
            [0.0; 3]
        } else {
            bsdf.eval(s.wi).diffuse.map(|x| x / s.pdf)
        };
        let parts = [diffuse, [0, 1, 2].map(|c| s.weight[c] - diffuse[c])];
        for (k, part) in parts.iter().enumerate() {
            for c in 0..3 {
                sum[k][c] += f64::from(part[c]);
            }
        }
    }
    sum.map(|v| v.map(|x| x / samples as f64))
}

impl FilmLayered {
    /// Scales the prepared metal's multiple-scattering lobe by `k` per channel.
    pub fn scale_metal_multiple_scattering(&mut self, k: V3) {
        self.film.scale_metal_multiple_scattering(k);
    }

    /// Scales what the prepared coat passes to the layers under it by `k` per channel. A film
    /// that [`FilmLayered`] reweighs has no coat over it.
    pub fn scale_coat_base(&mut self, k: V3) {
        self.film.scale_coat_base(k);
    }
}

impl Bsdf for FilmLayered {
    fn prepare(&mut self, inputs: &Inputs, view: V3) {
        self.film.prepare(inputs, view);
        self.scale = [1.0; 3];
        if inputs.thin_film_weight <= 0.0 || inputs.base_metalness >= 1.0 {
            return;
        }
        assert!(
            inputs.coat_weight == 0.0
                && inputs.fuzz_weight == 0.0
                && inputs.transmission_weight == 0.0
                && inputs.subsurface_weight == 0.0
                && inputs.base_metalness == 0.0,
            "FilmLayered takes a film over an opaque dielectric or a full metal: {inputs:?}"
        );
        // adobe's tables are of an untinted dielectric, and the film's reflectance is too.
        let white = Inputs {
            specular_color: [1.0; 3],
            ..*inputs
        };
        let plain = Inputs {
            base_weight: 1.0,
            base_color: [1.0; 3],
            thin_film_weight: 0.0,
            ..white
        };
        self.scratch.prepare(&white, view);
        self.plain.prepare(&plain, view);
        let [d, s_plain] = albedo_by_kind(&self.plain, SAMPLES);
        let [_, s_film] = albedo_by_kind(&self.scratch, FILM_SAMPLES);
        self.scale =
            [0, 1, 2].map(|c| ((d[c] + s_plain[c] - s_film[c]).max(0.0) / d[c].max(1e-6)) as f32);
    }

    fn eval(&self, wi: V3) -> Eval {
        let mut e = self.film.eval(wi);
        for c in 0..3 {
            e.diffuse[c] *= self.scale[c];
        }
        e
    }

    fn pdf(&self, wi: V3) -> f32 {
        self.film.pdf(wi)
    }

    fn sample(&self, u: V3) -> Option<Sample> {
        let mut s = self.film.sample(u)?;
        if !s.lobe.is(Lobe::SPECULAR) {
            // Only the diffuse changes; adobe's weight keeps the rest.
            let diffuse = self.film.eval(s.wi).diffuse;
            for c in 0..3 {
                s.weight[c] += (self.scale[c] - 1.0) * diffuse[c] / s.pdf;
            }
        }
        Some(s)
    }
}
