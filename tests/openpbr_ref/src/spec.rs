//! The OpenPBR spec's BSDF, built on adobe's reference: adobe's with these departures from the
//! spec changed.
//!
//! - **The diffuse base** takes the specular layer's albedo complement at the view alone, the
//!   spec's non-reciprocal albedo scaling, as Cycles, Karma and MaterialX's graph do. adobe's
//!   diffuse lobes also take it toward the light over its average ([`crate::layering`]).
//! - **A rough opaque dielectric** reflects what its interface returns after any number of
//!   microfacets, not single scattering alone ([`crate::layering`]).
//! - **A thin film** is averaged over the spectrum, as the spec recommends for RGB renderers, and
//!   layered over a diffuse base as the spec says ([`FilmLayered`]).
//! - **A rough coat widens the base's specular lobe** by the spec's coat "Roughening" formula,
//!   r'_B = lerp(r_B, min(1, r_B^4 + 2 r_C^4)^(1/4), coat_weight), from either side. adobe scales
//!   the r_C^4 term by 1 - 1/eta of the coat over the medium instead (`openpbr_bsdf.h`), so at
//!   coat IOR 1.5 it adds a sixth as much r^4, and seen from inside it adds none. [`Spec`] hands
//!   adobe the specular roughness that its own formula widens to the spec's r'_B.
//!
//! - **A rough metal scatters as Heitz et al.'s random walk**, which the spec names as the accurate
//!   account of light between microfacets ("Specular microfacet model"). Its single scattering has
//!   the height-correlated Smith term, where adobe's separable one loses more light at grazing
//!   angles. Its multiple scattering meets the Fresnel once per hit and at low roughness leaves
//!   mostly near the mirror direction, where adobe returns the lost energy on a cosine lobe weighted
//!   by the average Fresnel squared, as if that light always met exactly two microfacets, and by
//!   `specular_weight` once, where the spec has it in the Fresnel factor itself ("Metal"). adobe's
//!   lobe is also that of the isotropic metal of the same `specular_roughness`, where the walk
//!   keeps an anisotropic metal's energy and streak. [`Spec`] puts the walk's metal in place of
//!   adobe's under the same layers; a thin film over the metal stays out of the multiple scattering
//!   as it does out of adobe's lobe.
//!
//! - **A thin wall's subsurface** is diffuse reflection and transmission under the specular
//!   layer, which takes the complement of the specular albedo, so a white one reflects and
//!   transmits everything. adobe also gives the subsurface share its dielectric
//!   multiple-scattering lobe (`openpbr_bsdf.h` weighs it by `tinted_trans_including_sss`, not
//!   the thin-wall-aware weight its specular lobe takes), which adds up to 45% at roughness 1.
//!   [`Spec`] takes the rest of the lobes from adobe with that share made opaque, whose specular
//!   reflection is the same lobe and IOR and which has no such lobe.
//!
//! - **A thin wall's transmitting share keeps all the light it doesn't absorb.** adobe reflects a
//!   window's reflectance and transmits its transmittance through one GGX lobe each, the lower
//!   one mirrored through the sheet, and returns what their single scattering loses as a solid
//!   dielectric's multiple scattering, whose loss is another. A clear sheet then keeps 41% of the
//!   light at roughness 1 seen head-on and 127% at grazing. Its two factors also take different
//!   IORs under a coat, so they don't add up to 1 there either. The spec's white furnace takes in a
//!   clear translucent base at any roughness, under a coat too, and makes no exception for a thin
//!   wall. It also tints the first reflection alone by `specular_color`, where adobe tints what
//!   comes back out of the sheet too. [`Spec`] gives both sides the whole
//!   lobe of adobe's white metal, multiple scattering included, weighted by the reflectance and
//!   transmittance of a window whose front face lies under the coat and whose back one lies
//!   against the medium, the spec's thin wall, whose underside has no coat.
//!
//! - **Coat darkening** takes the spec's internal reflection coefficient K = lerp(K_s, K_r, r_b)
//!   and base albedo E_b ("Darkening"): K_s is the coat's Fresnel factor at the view, K_r reads
//!   the coat's hemispherical Fresnel albedo, r_b the unwidened `specular_roughness`, and E_b
//!   each slab's albedo at normal incidence, a dielectric's interface F_s over its body. adobe
//!   uses its average Fresnel fit for all of them and the widened roughness. [`Spec`] prepares
//!   adobe without darkening and scales what its coat passes below by `coat_darkening`,
//!   leaving the emission undarkened.
//!
//! - **Emission passes the coat without its darkening.** The spec's emission is
//!   lerp(1, T_coat, C) E, and its darkening scales the base's reflection alone (the coated
//!   base's f_base-substrate); adobe scales the emission by the darkening too
//!   (`openpbr_initialize_lobe` folds it into the base layer scale). [`Spec::emission_inputs`]
//!   takes the darkening out.
//!
//! r_C is the coat's roughness once the fuzz widens it, adobe's empirical widening, which the
//! spec has no formula for.

use orr_math::DVec3;

use crate::film::FilmLayered;
use crate::layering::MIN_MS_ALPHA;
use crate::microsurface::{Conductor, MultipleScattering, anisotropic_alpha};
use crate::walk::{base_ior, fresnel};
use crate::{Bsdf, Eval, Inputs, Lobe, Reference, Sample, V3};

/// Walks per prepared view for the metal's multiple scattering.
const METAL_WALKS: usize = 1 << 17;

/// The metal the walk gives, in place of adobe's.
struct Metal {
    /// adobe's metal alone, at the roughness it has under the coat, and the same without its
    /// multiple-scattering lobe.
    bare: FilmLayered,
    single: FilmLayered,
    conductor: Conductor,
    /// The frame of the stretched tangent, as its cosine and sine in the shading frame.
    rotation: [f64; 2],
    /// Toward the viewer, in that frame.
    view: DVec3,
    multiple: MultipleScattering,
}

impl Metal {
    /// `w`, in the frame of the stretched tangent and above the surface.
    fn local(w: V3, [c, s]: [f64; 2]) -> DVec3 {
        let [x, y, z] = w.map(f64::from);
        DVec3::new(x * c + y * s, y * c - x * s, z.abs()).normalize()
    }

    /// The change from adobe's metal to the walk's toward `wi`, per channel, where adobe's
    /// multiple-scattering lobe gives `multiple` under the layers. That lobe over the bare
    /// metal's is the metal's presence and what the layers pass.
    fn change(&self, multiple: V3, wi: V3) -> V3 {
        let (bare, single) = (self.bare.eval(wi).total(), self.single.eval(wi).total());
        let l = Self::local(wi, self.rotation);
        let correlation = self.conductor.correlation(self.view, l);
        let walk = self.multiple.eval(l);
        std::array::from_fn(|c| {
            let lobe = bare[c] - single[c];
            // A black channel has no lobe, nor has the far side.
            if lobe <= 0.0 {
                return 0.0;
            }
            let layers = multiple[c] / lobe;
            layers * (single[c] * (correlation - 1.0) as f32 + walk[c] as f32) - multiple[c]
        })
    }
}

/// adobe's reference with the spec's diffuse layering, coat roughening, thin film, thin walls and
/// rough metal. adobe's emission is the spec's for [`Spec::emission_inputs`].
pub struct Spec {
    inner: FilmLayered,
    /// adobe with a thin wall's subsurface share made opaque, whose lobes but the diffuse ones
    /// stand in for the inner one's, while `thin_subsurface`.
    opaque: FilmLayered,
    thin_subsurface: bool,
    /// A thin wall's transmitting share, where it has one.
    sheet: Option<Sheet>,
    /// `inner` without the metal's multiple-scattering lobe, where `metal` is set.
    without_metal: FilmLayered,
    /// Where the metal has a multiple-scattering lobe.
    metal: Option<Metal>,
}

impl Spec {
    /// The inputs for which the reference's emission is the spec's: `inputs` without the coat's
    /// darkening.
    pub fn emission_inputs(inputs: &Inputs) -> Inputs {
        Inputs {
            coat_darkening: 0.0,
            ..*inputs
        }
    }

    pub fn new() -> Self {
        Self {
            inner: FilmLayered::new(),
            opaque: FilmLayered::new(),
            thin_subsurface: false,
            sheet: None,
            without_metal: FilmLayered::new(),
            metal: None,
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

    /// The spec's value toward `wi`, where the inner BSDF's is `e`. The opaque copy's metal is the
    /// inner one's, so the change the walk makes to the inner one carries over.
    fn value(&self, e: Eval, wi: V3) -> Eval {
        let mut v = self.layered(e, wi);
        if let Some(metal) = &self.metal {
            let without = self.without_metal.eval(wi);
            let multiple = std::array::from_fn(|c| e.specular[c] - without.specular[c]);
            let change = metal.change(multiple, wi);
            for c in 0..3 {
                v.specular[c] += change[c];
            }
        }
        if let Some(sheet) = &self.sheet {
            let change = sheet.change(wi);
            for c in 0..3 {
                v.specular[c] += change[c];
            }
        }
        v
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

/// The hemispherical albedo of the Fresnel factor of relative IOR `eta`, 2 ∫ F(mu) mu dmu, by
/// the midpoint rule in mu^2, where the integrand is F alone.
fn fresnel_albedo(eta: f64) -> f64 {
    const POINTS: usize = 1 << 16;
    (0..POINTS)
        .map(|i| fresnel(eta, ((i as f64 + 0.5) / POINTS as f64).sqrt()))
        .sum::<f64>()
        / POINTS as f64
}

/// What the spec's coat darkening scales everything under the coat by, per channel, seen from
/// `view`: lerp(1, (1 - K) / (1 - E_b K), coat_weight coat_darkening).
fn coat_darkening(inputs: &Inputs, view: V3) -> V3 {
    let presence = f64::from(inputs.coat_weight * inputs.coat_darkening);
    if presence == 0.0 {
        return [1.0; 3];
    }
    let f = |x: f32| f64::from(x);
    let eta_c = f(inputs.coat_ior) / f(inputs.exterior_ior);
    let mu = (0..3)
        .map(|i| f(view[i]) * f(inputs.coat_normal[i]))
        .sum::<f64>()
        .abs();
    let k_smooth = fresnel(eta_c, mu);
    let k_rough = 1.0 - (1.0 - fresnel_albedo(eta_c)) / (eta_c * eta_c);
    // The base's IOR ratio to the coat, inverted under a denser one ("Total internal reflection"),
    // or to the medium around it ("Coat"), and its normal incidence Fresnel factor modulated by
    // specular_weight.
    let n_b = f(inputs.specular_ior);
    let coat = f(inputs.coat_weight);
    let eta_bc = n_b / f(inputs.coat_ior);
    let eta_s = n_b / f(inputs.exterior_ior) * (1.0 - coat) + eta_bc.max(1.0 / eta_bc) * coat;
    let f0 = ((eta_s - 1.0) / (eta_s + 1.0)).powi(2);
    let f_s = (f(inputs.specular_weight) * f0).clamp(0.0, 1.0);
    let r = f(inputs.specular_roughness);
    let metalness = f(inputs.base_metalness);
    let r_b = (1.0 + (r - 1.0) * f_s) * (1.0 - metalness) + r * metalness;
    let k = k_smooth + (k_rough - k_smooth) * r_b;
    let transmission = f(inputs.transmission_weight);
    let subsurface = f(inputs.subsurface_weight);
    let metal = metalness * f(inputs.specular_weight).min(1.0);
    let dielectric = 1.0 - metalness;
    let opaque = dielectric * (1.0 - transmission) * (1.0 - subsurface);
    let sss = dielectric * (1.0 - transmission) * subsurface;
    let trans = dielectric * transmission;
    std::array::from_fn(|c| {
        let base = f(inputs.base_color[c] * inputs.base_weight);
        let bodies = opaque * base
            + sss * f(inputs.subsurface_color[c])
            + trans * f(inputs.transmission_color[c]);
        let e_b =
            metal * base + dielectric * f_s * f(inputs.specular_color[c]) + (1.0 - f_s) * bodies;
        let delta = if e_b >= 1.0 {
            1.0
        } else {
            (1.0 - k) / (1.0 - e_b * k)
        };
        (1.0 + (delta - 1.0) * presence) as f32
    })
}

/// The transmitting share of a thin wall, from adobe's white metal, whose reflection loses nothing.
/// Everything here has the coat and fuzz over it, which cancel.
struct Sheet {
    /// Of the base.
    share: f32,
    /// adobe's thin wall that only transmits, which the sheet replaces.
    adobe: Reference,
    white: Reference,
    /// The coat and fuzz alone.
    layers: Reference,
    reflectance: V3,
    transmittance: V3,
    /// Of the view's cosine.
    side: f32,
}

impl Sheet {
    /// `inputs` with the specular roughness adobe takes, whose coat passes `darkening` to the base.
    fn new(inputs: &Inputs, darkening: V3, view: V3) -> Option<Self> {
        let share = (1.0 - inputs.base_metalness) * inputs.transmission_weight;
        if inputs.geometry_thin_walled == 0 || share <= 0.0 {
            return None;
        }
        assert!(
            inputs.coat_weight == 0.0 || inputs.coat_color == [1.0; 3],
            "Sheet mirrors a coat's tint of the light that leaves: {inputs:?}"
        );
        let prepared = |inputs: Inputs| {
            let mut bsdf = Reference::new();
            bsdf.prepare(&inputs, view);
            bsdf.scale_coat_base(darkening);
            bsdf
        };
        let metal = Inputs {
            base_metalness: 1.0,
            base_weight: 1.0,
            base_color: [1.0; 3],
            specular_weight: 1.0,
            specular_color: [1.0; 3],
            ..*inputs
        };
        let f = f64::from;
        let mu = f(view[2]).abs();
        let exterior = f(inputs.exterior_ior);
        let above = exterior + (f(inputs.coat_ior) - exterior) * f(inputs.coat_weight);
        // The specular weight moves the IOR of the base over what lies above it.
        let eta = base_ior(&Inputs {
            specular_ior: (f(inputs.specular_ior) / above) as f32,
            ..*inputs
        });
        let eta_back = eta * above / exterior;
        let back = fresnel(eta_back, mu);
        // The coat covers a part of the front face, bends the light on its way there and reflects
        // some of it before.
        let coat = f(inputs.coat_ior);
        let sin_coat = (1.0 - mu * mu).sqrt() * exterior / coat;
        let coated = fresnel(
            eta_back * exterior / coat,
            (1.0 - sin_coat * sin_coat).max(0.0).sqrt(),
        );
        let bare = 1.0 - f(inputs.coat_weight);
        let covered = f(inputs.coat_weight) * (1.0 - fresnel(coat / exterior, mu));
        // Nothing reaches a face whose coat reflects everything.
        let front = (bare * back + covered * coated) / (bare + covered).max(1e-6);
        let cos_inside = (1.0 - (1.0 - mu * mu) / (eta_back * eta_back))
            .max(0.0)
            .sqrt();
        // Every order of bounces between the faces.
        let window = [0, 1, 2].map(|c| {
            let passage = f(inputs.transmission_color[c]).powf(1.0 / cos_inside);
            let mut inside = (1.0 - front) * passage;
            // `specular_color` tints the first reflection alone.
            let (mut up, mut down) = (front * f(inputs.specular_color[c]), 0.0);
            while inside > 1e-9 {
                down += inside * (1.0 - back);
                inside *= back * passage;
                up += inside * (1.0 - front);
                inside *= front * passage;
            }
            (up as f32, down as f32)
        });
        Some(Self {
            share,
            adobe: prepared(Inputs {
                base_metalness: 0.0,
                transmission_weight: 1.0,
                ..*inputs
            }),
            white: prepared(metal),
            layers: prepared(Inputs {
                specular_weight: 0.0,
                ..metal
            }),
            reflectance: window.map(|w| w.0),
            transmittance: window.map(|w| w.1),
            side: view[2].signum(),
        })
    }

    /// What the sheet adds to adobe's value toward `wi`.
    fn change(&self, wi: V3) -> V3 {
        let up = wi[2] * self.side > 0.0;
        let toward = if up { wi } else { [wi[0], wi[1], -wi[2]] };
        let (white, layers) = (
            self.white.eval(toward).total(),
            self.layers.eval(toward).total(),
        );
        let adobe = self.adobe.eval(wi).total();
        std::array::from_fn(|c| {
            let lobe = white[c] - layers[c];
            let value = if up {
                layers[c] + self.reflectance[c] * lobe
            } else {
                self.transmittance[c] * lobe
            };
            self.share * (value - adobe[c])
        })
    }
}

/// The walk's metal, or `None` where adobe has no multiple-scattering lobe.
fn metal(inputs: &Inputs, view: V3) -> Option<Metal> {
    let (_, rough) = coat_and_base_roughness(inputs);
    let alpha = rough * rough;
    // OpenPBR's metal takes the specular weight in 0..1.
    let weight = f64::from(inputs.specular_weight).min(1.0);
    if alpha < MIN_MS_ALPHA || weight <= 0.0 {
        return None;
    }
    let f0 = [0, 1, 2].map(|i| f64::from(inputs.base_color[i] * inputs.base_weight));
    let tint = inputs.specular_color.map(f64::from);
    let conductor = Conductor {
        alpha: anisotropic_alpha(alpha, f64::from(inputs.specular_roughness_anisotropy)),
        f0,
        f82_tint: tint,
        weight,
    };
    let rotation = inputs.specular_rotation.map(f64::from);
    let local = Metal::local(view, rotation);
    let multiple = conductor.multiple_scattering(local, METAL_WALKS, 1);
    let alone = Inputs {
        specular_roughness: rough as f32,
        base_metalness: 1.0,
        coat_weight: 0.0,
        fuzz_weight: 0.0,
        ..*inputs
    };
    let mut bare = FilmLayered::new();
    bare.prepare(&alone, view);
    let mut single = FilmLayered::new();
    single.prepare(&alone, view);
    single.scale_metal_multiple_scattering([0.0; 3]);
    Some(Metal {
        bare,
        single,
        conductor,
        rotation,
        view: local,
        multiple,
    })
}

impl Bsdf for Spec {
    fn prepare(&mut self, inputs: &Inputs, view: V3) {
        let spec = Inputs {
            specular_roughness: adobe_specular_roughness(inputs, view),
            coat_darkening: 0.0,
            ..*inputs
        };
        let darkening = coat_darkening(inputs, view);
        self.inner.prepare(&spec, view);
        self.inner.scale_coat_base(darkening);
        self.thin_subsurface = spec.geometry_thin_walled != 0 && spec.subsurface_weight > 0.0;
        if self.thin_subsurface {
            self.opaque.prepare(
                &Inputs {
                    subsurface_weight: 0.0,
                    ..spec
                },
                view,
            );
            self.opaque.scale_coat_base(darkening);
        }
        self.sheet = Sheet::new(&spec, darkening, view);
        self.metal = None;
        if inputs.base_metalness > 0.0
            && let Some(metal) = metal(inputs, view)
        {
            self.without_metal.prepare(&spec, view);
            self.without_metal.scale_coat_base(darkening);
            self.without_metal.scale_metal_multiple_scattering([0.0; 3]);
            self.metal = Some(metal);
        }
    }

    fn eval(&self, wi: V3) -> Eval {
        self.value(self.inner.eval(wi), wi)
    }

    fn pdf(&self, wi: V3) -> f32 {
        self.inner.pdf(wi)
    }

    fn sample(&self, u: V3) -> Option<Sample> {
        let mut s = self.inner.sample(u)?;
        // The inner BSDF's density still draws it; only the value changes, and the delta lobes
        // take no part in that.
        if (self.thin_subsurface || self.sheet.is_some() || self.metal.is_some())
            && !s.lobe.is(Lobe::SPECULAR)
        {
            let e = self.inner.eval(s.wi);
            let (from, to) = (e.total(), self.value(e, s.wi).total());
            for c in 0..3 {
                s.weight[c] = (s.weight[c] + (to[c] - from[c]) / s.pdf).max(0.0);
            }
        }
        Some(s)
    }
}
