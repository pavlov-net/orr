//! The spec's layering of the diffuse base under the specular layer, built on adobe's reference.
//!
//! OpenPBR's "Glossy-diffuse" section gives two forms of albedo scaling and leaves the choice to
//! the implementation: the non-reciprocal one scales the diffuse by one minus the specular layer's
//! directional albedo at the view, and the reciprocal one by that complement at the view and
//! toward the light over its average. Both give a white base the same albedo, but they spread
//! light from one direction differently. adobe/openpbr-bsdf takes the reciprocal form for the
//! diffuse lobes (`openpbr_diffuse_lobe.h`), though the view's alone for its coat and fuzz.
//! Cycles, Karma and MaterialX's graph take the view's alone throughout, and orr follows them.
//! [`ViewLayered`] is adobe's with its diffuse lobes scaled to that form.

use crate::{Bsdf, Eval, Inputs, Lobe, Reference, Sample, V3};

/// adobe's reference with its diffuse lobes under the specular layer's complement at the view
/// alone.
pub struct ViewLayered {
    inner: Reference,
    /// The prepared inputs, where they have diffuse lobes.
    diffuse: Option<Inputs>,
}

impl ViewLayered {
    pub fn new() -> Self {
        Self {
            inner: Reference::new(),
            diffuse: None,
        }
    }

    /// [`Reference::prepare_at`].
    pub fn prepare_at(&mut self, inputs: &Inputs, view: V3, nm: V3) {
        self.inner.prepare_at(inputs, view, nm);
        self.diffuse = has_diffuse(inputs).then_some(*inputs);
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
        k.max(0.0)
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
