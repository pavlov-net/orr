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
//! r_C is the coat's roughness once the fuzz widens it, adobe's empirical widening, which the
//! spec has no formula for.

use crate::film::FilmLayered;
use crate::{Bsdf, Eval, Inputs, Sample, V3};

/// adobe's reference with the spec's coat roughening and thin film.
pub struct Spec {
    inner: FilmLayered,
}

impl Spec {
    pub fn new() -> Self {
        Self {
            inner: FilmLayered::new(),
        }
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
    }

    fn eval(&self, wi: V3) -> Eval {
        self.inner.eval(wi)
    }

    fn pdf(&self, wi: V3) -> f32 {
        self.inner.pdf(wi)
    }

    fn sample(&self, u: V3) -> Option<Sample> {
        self.inner.sample(u)
    }
}
