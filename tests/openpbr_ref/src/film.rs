//! The OpenPBR spec's layering of a thin film over an opaque dielectric base, built on adobe's
//! reference.
//!
//! The spec layers the dielectric's specular reflection over the diffuse base by albedo scaling:
//! the base takes one minus the specular layer's directional albedo from the view, and its white
//! furnace holds whatever the film ("White furnace testing"). adobe/openpbr-bsdf puts the film's
//! reflectance on the specular lobe but scales the diffuse by the plain dielectric's complement
//! from its tables, so a film that reflects less than the bare dielectric loses energy and one
//! that reflects more gains it.
//!
//! [`FilmLayered`] is adobe's BSDF with that one weight replaced, so that the film only moves
//! energy between the specular layer and the base, as the spec says a non-absorbing film does:
//! the diffuse is scaled by (D + S_plain - S_film) / D per channel, where S_film and S_plain are
//! the specular albedo with the film and without it, and D the diffuse albedo adobe gives a
//! white base under the plain dielectric, each integrated from adobe's own lobes by quasi-Monte
//! Carlo at [`SAMPLES`] directions. A white base then reflects what adobe's plain dielectric does, 1
//! in the furnace, and everything else is adobe's.

use crate::{Bsdf, Eval, Inputs, Lobe, Reference, Sample, V3};

/// Directions each albedo is integrated over.
pub const SAMPLES: usize = 1 << 17;

/// adobe's reference with the diffuse under a thin film weighted as the spec layers it. Takes
/// materials whose film lies over an opaque dielectric or a full metal: no coat, fuzz,
/// transmission or subsurface, metalness 0 or 1.
pub struct FilmLayered {
    film: Reference,
    /// Prepared for the albedos it integrates.
    scratch: Reference,
    scale: V3,
}

impl FilmLayered {
    pub fn new() -> Self {
        Self {
            film: Reference::new(),
            scratch: Reference::new(),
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
        let [_, s_film] = albedo_by_kind(&self.scratch, SAMPLES);
        self.scratch.prepare(&plain, view);
        let [d, s_plain] = albedo_by_kind(&self.scratch, SAMPLES);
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
