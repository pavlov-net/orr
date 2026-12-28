//! The spec's layering of the diffuse base under the specular layer, built on adobe's reference.
//!
//! OpenPBR's "Glossy-diffuse" section gives two forms of albedo scaling and leaves the choice to
//! the implementation: the non-reciprocal one scales the diffuse by one minus the specular layer's
//! directional albedo at the view, and the reciprocal one by that complement at the view and
//! toward the light over its average. Both give a white base the same albedo, but they spread
//! light from one direction differently. adobe/openpbr-bsdf takes the reciprocal form for the
//! diffuse lobes (`openpbr_diffuse_lobe.h`), though the view's alone for its coat and fuzz.
//! Cycles, Karma and MaterialX's graph take the view's alone throughout, and orr follows them.
//!
//! That albedo is all the interface reflects. A single-scattering microfacet lobe loses the light
//! that meets more than one microfacet, which the spec asks implementations to account for
//! ("Specular microfacet model"). adobe does so for its metal and its transmissive dielectric,
//! but passes an opaque dielectric's loss on to the diffuse base, so a rough dark surface
//! reflects too little. Here its reflection lobe is scaled to what Heitz et al.'s random walk
//! returns ([`Dielectric::albedo`]), and the diffuse lobes take the rest. The walk has the
//! interface's anisotropy, which adobe's table of the complement leaves out, though the spec's white
//! furnace holds at any anisotropy.
//!
//! [`ViewLayered`] is adobe's with both changed.

use orr_math::DVec3;

use crate::microsurface::Dielectric;
use crate::walk::fresnel;
use crate::{Bsdf, Eval, Inputs, Lobe, Reference, Sample, V3};

/// Walks for the plain dielectric's albedo.
const WALKS: usize = 1 << 16;

/// Walks for the albedo with a thin film at one wavelength, which [`crate::film`] averages with
/// the other wavelengths' of their own seeds.
const FILM_WALKS: usize = 1 << 11;

/// adobe's alpha below which its multiple-scattering lobes are off
/// (`OpenPBR_MinAlphaWithVisibleEnergyLoss`).
pub(crate) const MIN_MS_ALPHA: f64 = 0.04 * 0.04;

/// adobe's reference with its diffuse lobes under the specular layer's complement at the view
/// alone, and an opaque dielectric's reflection holding all its interface returns.
pub struct ViewLayered {
    inner: Reference,
    /// The prepared inputs, where they have diffuse lobes.
    diffuse: Option<Inputs>,
    /// What scales the diffuse lobes to what the plain opaque dielectric leaves them.
    left: f32,
}

impl ViewLayered {
    pub fn new() -> Self {
        Self {
            inner: Reference::new(),
            diffuse: None,
            left: 1.0,
        }
    }

    /// [`Reference::prepare_at`] with every channel at `nm`, a thin film's reflectance there
    /// included in all its interface returns. `plain` is prepared for the same inputs and view.
    pub fn prepare_at(&mut self, inputs: &Inputs, view: V3, nm: f32, plain: &Self) {
        self.inner.prepare_at(inputs, view, [nm; 3]);
        self.diffuse = plain.diffuse;
        self.left = plain.left;
        let film = |_, c: f64| f64::from(self.inner.opaque_reflectance(c as f32)[0]);
        if has_opaque(inputs)
            && let Some([single, all]) = self.albedos(view, film, FILM_WALKS, nm.to_bits().into())
        {
            self.inner
                .scale_opaque_reflection([(all / single) as f32; 3]);
        }
    }

    /// The share of the light from `view` that the prepared opaque dielectric's interface
    /// reflects in adobe's single scattering, and after any number of microfacets, where each
    /// reflects `reflectance` of its relative IOR and cosine. `None` where they are the same.
    fn albedos(
        &self,
        view: V3,
        reflectance: impl Fn(f64, f64) -> f64,
        walks: usize,
        seed: u64,
    ) -> Option<[f64; 2]> {
        let (eta, _, alpha, view) = self.inner.opaque_interface(view);
        let (eta, alpha) = (f64::from(eta), alpha.map(f64::from));
        if alpha[0].max(alpha[1]) < MIN_MS_ALPHA {
            return None;
        }
        let interface = Dielectric {
            alpha,
            eta,
            reflectance: |c| reflectance(eta, c),
        };
        let view = DVec3::from(view.map(f64::from)).normalize();
        let single = interface.separable_albedo(view);
        (single > 0.0).then(|| [single, interface.albedo(view, walks, seed)])
    }

    /// What scales adobe's diffuse lobes toward `wi`. Where the specular layer's complement
    /// toward `wi` is 0, adobe's lobes are 0 and the spec's are not, so there is nothing to scale.
    fn scale(&self, wi: V3) -> f32 {
        let k = self.inner.diffuse_view_side_scale(wi);
        if let Some(inputs) = &self.diffuse {
            assert!(
                k >= 0.0,
                "ViewLayered has no diffuse toward {wi:?}, where adobe's specular layer passes none: {inputs:?}"
            );
        }
        k.max(0.0) * self.left
    }

    /// [`Reference::scale_metal_multiple_scattering`].
    pub fn scale_metal_multiple_scattering(&mut self, k: V3) {
        self.inner.scale_metal_multiple_scattering(k);
    }

    /// [`Reference::scale_coat_base`].
    pub fn scale_coat_base(&mut self, k: V3) {
        self.inner.scale_coat_base(k);
    }
}

impl Default for ViewLayered {
    fn default() -> Self {
        Self::new()
    }
}

impl Bsdf for ViewLayered {
    fn prepare(&mut self, inputs: &Inputs, view: V3) {
        self.inner.prepare(inputs, view);
        self.diffuse = has_diffuse(inputs).then_some(*inputs);
        self.left = 1.0;
        if has_opaque(inputs)
            && let Some([single, all]) = self.albedos(view, fresnel, WALKS, 1)
        {
            self.inner
                .scale_opaque_reflection([(all / single) as f32; 3]);
            let (_, passed, alpha, _) = self.inner.opaque_interface(view);
            if passed > 0.0 {
                // adobe's table is an isotropic interface's.
                self.left = if alpha[0] == alpha[1] {
                    (1.0 - (all - single) as f32 / passed).max(0.0)
                } else {
                    (1.0 - all) as f32 / passed
                };
            }
        }
    }

    fn eval(&self, wi: V3) -> Eval {
        let mut e = self.inner.eval(wi);
        let k = self.scale(wi);
        e.diffuse = e.diffuse.map(|d| d * k);
        e
    }

    fn pdf(&self, wi: V3) -> f32 {
        self.inner.pdf(wi)
    }

    fn sample(&self, u: V3) -> Option<Sample> {
        let mut s = self.inner.sample(u)?;
        // adobe's density still draws it; only the diffuse value changes, and the delta lobes
        // take no part in that.
        if !s.lobe.is(Lobe::SPECULAR) {
            let diffuse = self.inner.eval(s.wi).diffuse;
            let k = self.scale(s.wi);
            for c in 0..3 {
                s.weight[c] = (s.weight[c] + (k - 1.0) * diffuse[c] / s.pdf).max(0.0);
            }
        }
        Some(s)
    }
}

/// Whether `inputs` give adobe's diffuse lobes any albedo: a dielectric base, or a thin wall's
/// subsurface.
fn has_diffuse(i: &Inputs) -> bool {
    i.base_metalness < 1.0
        && i.transmission_weight < 1.0
        && (i.base_weight > 0.0 && i.base_color != [0.0; 3]
            || i.geometry_thin_walled != 0 && i.subsurface_weight > 0.0)
}

/// Whether `inputs` have an opaque dielectric share, which a thin wall's subsurface is part of.
fn has_opaque(i: &Inputs) -> bool {
    i.base_metalness < 1.0
        && i.transmission_weight < 1.0
        && (i.subsurface_weight < 1.0 || i.geometry_thin_walled != 0)
}
