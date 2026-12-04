//! The OpenPBR spec's BSDF, built on adobe's reference: adobe's with these departures from the
//! spec changed.
//!
//! - **A thin film** is averaged over the spectrum, as the spec recommends for RGB renderers, and
//!   layered over a diffuse base as the spec says ([`FilmLayered`]).
//! - **A rough coat widens the base's specular lobe** by the spec's coat "Roughening" formula,
//!   r'_B = lerp(r_B, min(1, r_B^4 + 2 r_C^4)^(1/4), coat_weight), from either side. adobe scales
//!   the r_C^4 term by 1 - 1/eta of the coat over the medium instead (`openpbr_bsdf.h`), so at
//!   coat IOR 1.5 it adds a sixth as much r^4, and seen from inside it adds none. [`Spec`] hands
//!   adobe the specular roughness that its own formula widens to the spec's r'_B.
//!
//! - **A thin wall's subsurface** is diffuse reflection and transmission under the specular
//!   layer, which takes the complement of the specular albedo, so a white one reflects and
//!   transmits everything. adobe also gives the subsurface share its dielectric
//!   multiple-scattering lobe (`openpbr_bsdf.h` weighs it by `tinted_trans_including_sss`, not
//!   the thin-wall-aware weight its specular lobe takes), which adds up to 45% at roughness 1.
//!   [`Spec`] takes the rest of the lobes from adobe with that share made opaque, whose specular
//!   reflection is the same lobe and IOR and which has no such lobe. Coat darkening reads the
//!   base's albedo, which that copy changes, so [`Spec`] takes no such sheet under a darkening
//!   coat.
//!
//! r_C is the coat's roughness once the fuzz widens it, adobe's empirical widening, which the
//! spec has no formula for.

use crate::film::FilmLayered;
use crate::{Bsdf, Eval, Inputs, Lobe, Sample, V3};

/// adobe's reference with the spec's coat roughening, thin film and thin-walled subsurface.
pub struct Spec {
    inner: FilmLayered,
    /// adobe with a thin wall's subsurface share made opaque, whose lobes but the diffuse ones
    /// stand in for the inner one's, while `thin_subsurface`.
    opaque: FilmLayered,
    thin_subsurface: bool,
}

impl Spec {
    pub fn new() -> Self {
        Self {
            inner: FilmLayered::new(),
            opaque: FilmLayered::new(),
            thin_subsurface: false,
        }
    }

    /// `e`, the inner BSDF's value toward `wi`, with its lobes but the diffuse ones the opaque
    /// copy's.
    fn layered(&self, mut e: Eval, wi: V3) -> Eval {
        if self.thin_subsurface {
            e.specular = self.opaque.eval(wi).specular;
        }
        e
    }
}

impl Default for Spec {
    fn default() -> Self {
        Self::new()
    }
}

fn fourth_power(x: f64) -> f64 {
    (x * x) * (x * x)
}

/// `rough` widened by a layer of roughness `over` whose r^4 counts `scale` times, at presence
/// `weight`: the form of adobe's and the spec's roughening.
fn widened(rough: f64, over: f64, scale: f64, weight: f64) -> f64 {
    let full = (fourth_power(rough) + scale * fourth_power(over))
        .min(1.0)
        .powf(0.25);
    rough + (full - rough) * weight
}

/// The specular roughness to give adobe so that its coat roughening yields the spec's, for a
/// view from `view` (unit, toward the viewer).
pub fn adobe_specular_roughness(inputs: &Inputs, view: V3) -> f32 {
    if inputs.coat_weight <= 0.0 {
        return inputs.specular_roughness;
    }
    let inside = view[2] < 0.0 && inputs.geometry_thin_walled == 0;
    let fuzz = f64::from(inputs.fuzz_color.iter().sum::<f32>()) / 3.0
        * f64::from(inputs.fuzz_roughness)
        * 0.005;
    let coat = widened(
        f64::from(inputs.coat_roughness),
        f64::from(inputs.fuzz_roughness),
        fuzz,
        f64::from(inputs.fuzz_weight),
    );
    let eta = f64::from(inputs.coat_ior) / f64::from(inputs.exterior_ior);
    let adobe_scale = if inside {
        0.0
    } else {
        1.0 - if eta >= 1.0 { 1.0 / eta } else { eta }
    };
    let weight = f64::from(inputs.coat_weight);
    let rough = f64::from(inputs.specular_roughness);
    let target = widened(rough, coat, 2.0, weight);
    // adobe's widening rises with the roughness it starts from, from at most the spec's at 0
    // (its scale is below 2) to 1 at 1, so it meets the target.
    let (mut low, mut high) = (0.0f64, 1.0f64);
    for _ in 0..60 {
        let mid = 0.5 * (low + high);
        if widened(mid, coat, adobe_scale, weight) < target {
            low = mid;
        } else {
            high = mid;
        }
    }
    (0.5 * (low + high)) as f32
}

impl Bsdf for Spec {
    fn prepare(&mut self, inputs: &Inputs, view: V3) {
        let spec = Inputs {
            specular_roughness: adobe_specular_roughness(inputs, view),
            ..*inputs
        };
        self.inner.prepare(&spec, view);
        self.thin_subsurface = spec.geometry_thin_walled != 0 && spec.subsurface_weight > 0.0;
        if self.thin_subsurface {
            assert!(
                spec.coat_weight * spec.coat_darkening == 0.0,
                "Spec takes no thin-walled subsurface under a darkening coat: {inputs:?}"
            );
            self.opaque.prepare(
                &Inputs {
                    subsurface_weight: 0.0,
                    ..spec
                },
                view,
            );
        }
    }

    fn eval(&self, wi: V3) -> Eval {
        self.layered(self.inner.eval(wi), wi)
    }

    fn pdf(&self, wi: V3) -> f32 {
        self.inner.pdf(wi)
    }

    fn sample(&self, u: V3) -> Option<Sample> {
        let mut s = self.inner.sample(u)?;
        if self.thin_subsurface && !s.lobe.is(Lobe::SPECULAR) {
            // The inner BSDF's density still draws it; only the value changes.
            let (full, layered) = (self.inner.eval(s.wi), self.opaque.eval(s.wi));
            for c in 0..3 {
                s.weight[c] =
                    (s.weight[c] + (layered.specular[c] - full.specular[c]) / s.pdf).max(0.0);
            }
        }
        Some(s)
    }
}
