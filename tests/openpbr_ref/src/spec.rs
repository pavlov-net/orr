//! The OpenPBR spec's BSDF, built on adobe's reference: adobe's with these departures from the
//! spec changed.
//!
//! - **The diffuse base** takes the specular layer's albedo complement at the view alone, the
//!   spec's non-reciprocal albedo scaling, as Cycles, Karma and MaterialX's graph do. adobe's
//!   diffuse lobes also take it toward the light over its average ([`crate::layering`]).
//! - **A thin film** is averaged over the spectrum, as the spec recommends for RGB renderers, and
//!   layered over a diffuse base as the spec says ([`FilmLayered`]).
//! - **A rough coat widens the base's specular lobe** by the spec's coat "Roughening" formula,
//!   r'_B = lerp(r_B, min(1, r_B^4 + 2 r_C^4)^(1/4), coat_weight), from either side. adobe scales
//!   the r_C^4 term by 1 - 1/eta of the coat over the medium instead (`openpbr_bsdf.h`), so at
//!   coat IOR 1.5 it adds a sixth as much r^4, and seen from inside it adds none. [`Spec`] hands
//!   adobe the specular roughness that its own formula widens to the spec's r'_B.
//!
//! - **A rough metal's multiple scattering meets the Fresnel once per microfacet hit.** adobe
//!   returns the energy single scattering loses as a lobe weighted by the average Fresnel squared,
//!   as if that light always met exactly two microfacets. The spec names Heitz et al.'s random
//!   walk as the accurate account ("Specular microfacet model"), and there the light that meets
//!   two or more microfacets averages fewer than F_avg^2 at high roughness, where it meets more.
//!   [`Spec`] keeps adobe's lobe and scales it toward each direction by the walk's Fresnel factor
//!   of the light leaving that way over F_avg^2 ([`Conductor::multiple_scattering_fresnel`]),
//!   and its albedo and sampling by the factor over all of it. adobe's single scattering keeps
//!   its separable Smith term, and a thin film over the metal stays out of the factor as it does
//!   out of adobe's lobe.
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
//! - **Emission passes the coat without its darkening.** The spec's emission is
//!   lerp(1, T_coat, C) E, and its darkening scales the base's reflection alone (the coated
//!   base's f_base-substrate); adobe scales the emission by the darkening too
//!   (`openpbr_initialize_lobe` folds it into the base layer scale). [`Spec::emission`] takes
//!   adobe's with no darkening.
//!
//! r_C is the coat's roughness once the fuzz widens it, adobe's empirical widening, which the
//! spec has no formula for.

use orr_math::DVec3;

use crate::film::FilmLayered;
use crate::microsurface::{Conductor, MultipleFresnel, f82_average};
use crate::{Bsdf, Eval, Inputs, Lobe, Reference, Sample, V3};

/// Walks per prepared view for the metal's multiple-scattering Fresnel factor.
const METAL_WALKS: usize = 1 << 18;

/// adobe's alpha below which its multiple-scattering lobes are off
/// (`OpenPBR_MinAlphaWithVisibleEnergyLoss`).
const MIN_MS_ALPHA: f64 = 0.04 * 0.04;

/// adobe's reference with the spec's diffuse layering, coat roughening, thin film, thin-walled
/// subsurface and metal multiple scattering; [`Spec::emission`] gives the spec's emission.
pub struct Spec {
    inner: FilmLayered,
    /// adobe with a thin wall's subsurface share made opaque, whose lobes but the diffuse ones
    /// stand in for the inner one's, while `thin_subsurface`.
    opaque: FilmLayered,
    thin_subsurface: bool,
    /// `inner` without the metal's multiple-scattering lobe, where `metal` is set.
    without_metal: FilmLayered,
    /// The walk's Fresnel factor where the metal has a multiple-scattering lobe.
    metal: Option<MultipleFresnel>,
}

impl Spec {
    pub fn new() -> Self {
        Self {
            inner: FilmLayered::new(),
            opaque: FilmLayered::new(),
            thin_subsurface: false,
            without_metal: FilmLayered::new(),
            metal: None,
        }
    }

    /// `e`, the inner BSDF's value toward `wi`, with the metal's multiple-scattering lobe scaled
    /// toward `wi`.
    fn toward(&self, mut e: Eval, wi: V3) -> Eval {
        let Some(walk) = &self.metal else { return e };
        let toward = walk.toward(f64::from(wi[2]).abs());
        let without = self.without_metal.eval(wi);
        for c in 0..3 {
            // The prepared lobe has the factor over all of the light; a black channel has none.
            let k = if walk.all[c] > 0.0 {
                (toward[c] / walk.all[c]) as f32
            } else {
                1.0
            };
            e.diffuse[c] = without.diffuse[c] + (e.diffuse[c] - without.diffuse[c]) * k;
            e.specular[c] = without.specular[c] + (e.specular[c] - without.specular[c]) * k;
        }
        e
    }

    /// `e`, the inner BSDF's value toward `wi`, with its lobes but the diffuse ones the opaque
    /// copy's.
    fn layered(&self, mut e: Eval, wi: V3) -> Eval {
        if self.thin_subsurface {
            e.specular = self.opaque.eval(wi).specular;
        }
        e
    }

    /// The spec's value toward `wi`. The opaque copy's metal lobe is the inner one's, so the
    /// change the walk makes to the inner one carries over.
    fn value(&self, wi: V3) -> Eval {
        let e = self.inner.eval(wi);
        let (mut v, toward) = (self.layered(e, wi), self.toward(e, wi));
        for c in 0..3 {
            v.diffuse[c] += toward.diffuse[c] - e.diffuse[c];
            v.specular[c] += toward.specular[c] - e.specular[c];
        }
        v
    }
}

impl Spec {
    /// The emission of `inputs` seen from `view` (unit, toward the viewer) through the coat and
    /// fuzz, which it prepares `r` for.
    pub fn emission(r: &mut Reference, inputs: &Inputs, view: V3) -> V3 {
        r.prepare(
            &Inputs {
                coat_darkening: 0.0,
                ..*inputs
            },
            view,
        );
        r.emission()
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

/// The coat's roughness once the fuzz widens it, and the specular roughness the spec's coat
/// roughening widens the base's to.
fn coat_and_base_roughness(inputs: &Inputs) -> (f64, f64) {
    let fuzz = f64::from(inputs.fuzz_color.iter().sum::<f32>()) / 3.0
        * f64::from(inputs.fuzz_roughness)
        * 0.005;
    let coat = widened(
        f64::from(inputs.coat_roughness),
        f64::from(inputs.fuzz_roughness),
        fuzz,
        f64::from(inputs.fuzz_weight),
    );
    let rough = f64::from(inputs.specular_roughness);
    (
        coat,
        widened(rough, coat, 2.0, f64::from(inputs.coat_weight)),
    )
}

/// The specular roughness to give adobe so that its coat roughening yields the spec's, for a
/// view from `view` (unit, toward the viewer).
fn adobe_specular_roughness(inputs: &Inputs, view: V3) -> f32 {
    if inputs.coat_weight <= 0.0 {
        return inputs.specular_roughness;
    }
    let inside = view[2] < 0.0 && inputs.geometry_thin_walled == 0;
    let (coat, target) = coat_and_base_roughness(inputs);
    let eta = f64::from(inputs.coat_ior) / f64::from(inputs.exterior_ior);
    let adobe_scale = if inside {
        0.0
    } else {
        1.0 - if eta >= 1.0 { 1.0 / eta } else { eta }
    };
    let weight = f64::from(inputs.coat_weight);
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

/// The random walk's Fresnel factor of a metal's multiple scattering and what scales adobe's
/// lobe to it over all of the light, per channel, or `None` where adobe has no such lobe.
fn metal_multiple_scattering(inputs: &Inputs, view: V3) -> Option<(MultipleFresnel, V3)> {
    let (_, rough) = coat_and_base_roughness(inputs);
    let alpha = rough * rough;
    if alpha < MIN_MS_ALPHA {
        return None;
    }
    // The spec's anisotropic alphas, with the view turned into the frame of the stretched
    // tangent; adobe's lobe itself is isotropic.
    let a = f64::from(inputs.specular_roughness_anisotropy);
    let along = alpha * (2.0 / (1.0 + (1.0 - a) * (1.0 - a))).sqrt();
    let [c, s] = inputs.specular_rotation.map(f64::from);
    let v = DVec3::new(
        f64::from(view[0]),
        f64::from(view[1]),
        f64::from(view[2]).abs(),
    )
    .normalize();
    let v = DVec3::new(v.x * c + v.y * s, v.y * c - v.x * s, v.z);
    let f0 = [0, 1, 2].map(|i| f64::from(inputs.base_color[i] * inputs.base_weight));
    let tint = inputs.specular_color.map(f64::from);
    let metal = Conductor {
        alpha: [along, (1.0 - a) * along],
        f0,
        f82_tint: tint,
    };
    let walk = metal.multiple_scattering_fresnel(v, METAL_WALKS, 1)?;
    let scale = [0, 1, 2].map(|i| {
        let average = f82_average(f0[i], tint[i]);
        let adobe = average * average;
        // A black channel has no lobe to scale.
        if adobe > 0.0 {
            (walk.all[i] / adobe) as f32
        } else {
            1.0
        }
    });
    Some((walk, scale))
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
        self.metal = None;
        if inputs.base_metalness > 0.0
            && let Some((walk, scale)) = metal_multiple_scattering(inputs, view)
        {
            self.inner.scale_metal_multiple_scattering(scale);
            if self.thin_subsurface {
                self.opaque.scale_metal_multiple_scattering(scale);
            }
            self.without_metal.prepare(&spec, view);
            self.without_metal.scale_metal_multiple_scattering([0.0; 3]);
            self.metal = Some(walk);
        }
    }

    fn eval(&self, wi: V3) -> Eval {
        self.value(wi)
    }

    fn pdf(&self, wi: V3) -> f32 {
        self.inner.pdf(wi)
    }

    fn sample(&self, u: V3) -> Option<Sample> {
        let mut s = self.inner.sample(u)?;
        // The inner BSDF's density still draws it; only the value changes, and the delta lobes
        // take no part in that.
        if (self.thin_subsurface || self.metal.is_some()) && !s.lobe.is(Lobe::SPECULAR) {
            let (from, to) = (self.inner.eval(s.wi).total(), self.value(s.wi).total());
            for c in 0..3 {
                s.weight[c] = (s.weight[c] + (to[c] - from[c]) / s.pdf).max(0.0);
            }
        }
        Some(s)
    }
}
