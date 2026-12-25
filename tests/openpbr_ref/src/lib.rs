//! The OpenPBR reference BSDF on the CPU and GPU and the harness that checks a BSDF
//! with it.
//!
//! Builds of adobe/openpbr-bsdf implement [`Bsdf`]: [`Reference`], its own C++ with GLM;
//! [`SlangCpu`], `orr_lighting.openpbr` through Slang's C++ target with the tables compiled in; and
//! [`SlangGpu`], `orr_lighting.openpbr` in a Vulkan compute kernel reading the
//! tables from the descriptor heap. [`harness`] holds the checks that hold for any correct
//! BSDF (energy, sampling against the density, reciprocity) and the comparison of two
//! BSDFs; [`report`] runs them over [`materials::grid`] and writes the tables. A real-time
//! approximation joins the harness by implementing [`Bsdf`], and [`fit`] fits its
//! coefficients to the reference when it also implements [`fit::Fit`].
//!
//! [`walk`] is a CPU reference of the real-time subsurface walk on analytic shapes, and
//! [`microsurface`] Heitz et al.'s random walk between a rough conductor's microfacets.
//!
//! Directions are unit vectors in the shading frame: the normal is +z and the tangent +x.

#![allow(missing_docs, reason = "not an API")]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

pub mod film;
pub mod fit;
pub mod harness;
pub mod layering;
pub mod materials;
pub mod microsurface;
pub mod report;
mod slang_gpu;
pub mod spec;
pub mod walk;

pub use slang_gpu::{Luts, SlangGpu, log_to_stderr};

/// `gpu/` compiled to SPIR-V: `openpbr_cases` runs the same calls with heap LUTs.
pub mod gpu {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}

pub use gpu::types::Inputs;

type V3 = [f32; 3];

impl Default for Inputs {
    /// The reference's defaults (`openpbr_make_default_resolved_inputs`) in vacuum. Its lengths
    /// other than `thin_film_thickness` are in world units, which the BSDFs under test read as
    /// meters.
    fn default() -> Self {
        Self {
            base_weight: 1.0,
            base_color: [0.8; 3],
            base_diffuse_roughness: 0.0,
            base_metalness: 0.0,
            subsurface_weight: 0.0,
            subsurface_color: [0.8; 3],
            subsurface_radius: 1.0,
            subsurface_radius_scale: [1.0, 0.5, 0.25],
            subsurface_scatter_anisotropy: 0.0,
            specular_weight: 1.0,
            specular_color: [1.0; 3],
            specular_roughness: 0.3,
            specular_roughness_anisotropy: 0.0,
            specular_ior: 1.5,
            specular_rotation: [1.0, 0.0],
            coat_weight: 0.0,
            coat_color: [1.0; 3],
            coat_roughness: 0.0,
            coat_roughness_anisotropy: 0.0,
            coat_ior: 1.6,
            coat_darkening: 1.0,
            coat_rotation: [1.0, 0.0],
            coat_normal: [0.0, 0.0, 1.0],
            fuzz_weight: 0.0,
            fuzz_color: [1.0; 3],
            fuzz_roughness: 0.5,
            transmission_weight: 0.0,
            transmission_color: [1.0; 3],
            transmission_depth: 0.0,
            transmission_scatter: [0.0; 3],
            transmission_scatter_anisotropy: 0.0,
            transmission_dispersion_scale: 0.0,
            transmission_dispersion_abbe_number: 20.0,
            thin_film_weight: 0.0,
            thin_film_thickness: 0.5,
            thin_film_ior: 1.4,
            emission_luminance: 0.0,
            emission_color: [1.0; 3],
            geometry_opacity: 1.0,
            geometry_thin_walled: 0,
            exterior_ior: 1.0,
        }
    }
}

/// `openpbr_eval`: BSDF times the cosine of the light direction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Eval {
    pub diffuse: V3,
    pub specular: V3,
}

impl Eval {
    pub fn total(&self) -> V3 {
        [0, 1, 2].map(|c| self.diffuse[c] + self.specular[c])
    }
}

/// `openpbr_sample` when it succeeds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    pub wi: V3,
    /// BSDF times cosine over the density, over every lobe.
    pub weight: V3,
    /// Density per solid angle; for an ideal-specular lobe, the discrete probability.
    pub pdf: f32,
    pub lobe: Lobe,
}

/// `OpenPBR_BsdfLobeType` flags of a sampled direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Lobe(pub u32);

impl Lobe {
    pub const REFLECTION: u32 = 1;
    pub const TRANSMISSION: u32 = 2;
    pub const DIFFUSE: u32 = 4;
    pub const GLOSSY: u32 = 8;
    pub const SPECULAR: u32 = 16;
    pub const VOLUME: u32 = 32;

    pub fn is(self, flag: u32) -> bool {
        self.0 & flag != 0
    }

    /// For example "reflection glossy" or "transmission specular volume".
    pub fn name(self) -> String {
        let names = [
            (Self::REFLECTION, "reflection"),
            (Self::TRANSMISSION, "transmission"),
            (Self::DIFFUSE, "diffuse"),
            (Self::GLOSSY, "glossy"),
            (Self::SPECULAR, "specular"),
            (Self::VOLUME, "volume"),
        ];
        let parts: Vec<&str> = names
            .iter()
            .filter(|(f, _)| self.is(*f))
            .map(|(_, n)| *n)
            .collect();
        if parts.is_empty() {
            "none".to_owned()
        } else {
            parts.join(" ")
        }
    }
}

/// A BSDF the harness can drive: prepared once per material and view, then evaluated,
/// sampled and asked for densities.
///
/// The harness calls the `_all` forms and [`Bsdf::eval_pairs`]; their defaults loop over the
/// single calls, and a BSDF that runs many calls at once overrides them.
pub trait Bsdf {
    /// Prepares `inputs` seen from `view` (unit, toward the viewer).
    fn prepare(&mut self, inputs: &Inputs, view: V3);
    fn eval(&self, wi: V3) -> Eval;
    fn pdf(&self, wi: V3) -> f32;
    /// `None` when the BSDF produces no direction for `u`.
    fn sample(&self, u: V3) -> Option<Sample>;

    fn eval_all(&self, wi: &[V3]) -> Vec<Eval> {
        wi.iter().map(|&d| self.eval(d)).collect()
    }

    fn pdf_all(&self, wi: &[V3]) -> Vec<f32> {
        wi.iter().map(|&d| self.pdf(d)).collect()
    }

    fn sample_all(&self, u: &[V3]) -> Vec<Option<Sample>> {
        u.iter().map(|&u| self.sample(u)).collect()
    }

    /// For each `[view, wi]`, `eval(wi)` of `inputs` prepared from `view`. The BSDF is left
    /// prepared for an unspecified view.
    fn eval_pairs(&mut self, inputs: &Inputs, pairs: &[[V3; 2]]) -> Vec<Eval> {
        pairs
            .iter()
            .map(|&[view, wi]| {
                self.prepare(inputs, view);
                self.eval(wi)
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Volume {
    pub extinction: V3,
    pub albedo: V3,
    pub anisotropy: f32,
}

macro_rules! openpbr_bsdf {
    ($(#[$doc:meta])* $name:ident, $inputs_size:ident, $prepared_size:ident, $prepare:ident,
     $eval:ident, $pdf:ident, $sample:ident, $volume:ident, $emission:ident) => {
        $(#[$doc])*
        pub struct $name {
            prepared: Vec<u128>,
        }

        impl $name {
            pub fn new() -> Self {
                // SAFETY: the size queries read nothing.
                let (inputs, prepared) = unsafe { (ffi::$inputs_size(), ffi::$prepared_size()) };
                assert_eq!(
                    inputs as usize,
                    size_of::<Inputs>(),
                    "{} lays out Inputs differently from the generated struct",
                    stringify!($name)
                );
                let mut bsdf = Self {
                    prepared: vec![0; (prepared as usize).div_ceil(16)],
                };
                bsdf.prepare(&Inputs::default(), [0.0, 0.0, 1.0]);
                bsdf
            }

            /// The homogeneous interior medium of the prepared material.
            pub fn volume(&self) -> Volume {
                let mut v = Volume::default();
                // SAFETY: `prepared` holds a prepared BSDF; the outputs are 3, 3 and 1 floats.
                unsafe {
                    ffi::$volume(
                        self.prepared.as_ptr().cast(),
                        v.extinction.as_mut_ptr(),
                        v.albedo.as_mut_ptr(),
                        &mut v.anisotropy,
                    )
                };
                v
            }

            /// Emission in nits after the coat and fuzz.
            pub fn emission(&self) -> V3 {
                let mut e = [0.0; 3];
                // SAFETY: as in `volume`.
                unsafe { ffi::$emission(self.prepared.as_ptr().cast(), e.as_mut_ptr()) };
                e
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl Bsdf for $name {
            fn prepare(&mut self, inputs: &Inputs, view: V3) {
                // SAFETY: `prepared` has the size the library reports, 16-byte aligned.
                unsafe { ffi::$prepare(inputs, view.as_ptr(), self.prepared.as_mut_ptr().cast()) };
            }

            fn eval(&self, wi: V3) -> Eval {
                let mut e = Eval::default();
                // SAFETY: `prepared` holds a prepared BSDF; the outputs are 3 floats each.
                unsafe {
                    ffi::$eval(
                        self.prepared.as_ptr().cast(),
                        wi.as_ptr(),
                        e.diffuse.as_mut_ptr(),
                        e.specular.as_mut_ptr(),
                    )
                };
                e
            }

            fn pdf(&self, wi: V3) -> f32 {
                // SAFETY: as in `eval`.
                unsafe { ffi::$pdf(self.prepared.as_ptr().cast(), wi.as_ptr()) }
            }

            fn sample(&self, u: V3) -> Option<Sample> {
                let (mut wi, mut weight, mut pdf, mut lobe) = ([0.0; 3], [0.0; 3], 0.0, 0);
                // SAFETY: as in `eval`.
                unsafe {
                    ffi::$sample(
                        self.prepared.as_ptr().cast(),
                        u.as_ptr(),
                        wi.as_mut_ptr(),
                        weight.as_mut_ptr(),
                        &mut pdf,
                        &mut lobe,
                    )
                };
                (pdf > 0.0).then_some(Sample {
                    wi,
                    weight,
                    pdf,
                    lobe: Lobe(lobe),
                })
            }
        }
    };
}

openpbr_bsdf!(
    /// adobe/openpbr-bsdf's C++ build with GLM: the reference.
    Reference,
    ref_openpbr_inputs_size,
    ref_openpbr_prepared_size,
    ref_openpbr_prepare,
    ref_openpbr_eval,
    ref_openpbr_pdf,
    ref_openpbr_sample,
    ref_openpbr_volume,
    ref_openpbr_emission
);

impl Reference {
    /// Scales the prepared metal's multiple-scattering lobe by `k` per channel.
    pub fn scale_metal_multiple_scattering(&mut self, k: V3) {
        // SAFETY: `prepared` holds a prepared BSDF; `k` is 3 floats.
        unsafe {
            ffi::ref_openpbr_scale_metal_multiple_scattering(
                self.prepared.as_mut_ptr().cast(),
                k.as_ptr(),
            );
        }
    }

    /// The prepared opaque dielectric's interface as seen from `view`: its relative IOR, the
    /// complement of adobe's albedo for its single scattering without a film, its GGX alphas, and
    /// the view in their frame.
    pub fn opaque_interface(&self, view: V3) -> (f32, f32, [f32; 2], V3) {
        let mut out = [0.0; 7];
        // SAFETY: `prepared` holds a prepared BSDF; `view` is 3 floats and `out` holds the 7
        // written.
        unsafe {
            ffi::ref_openpbr_opaque_interface(
                self.prepared.as_ptr().cast(),
                view.as_ptr(),
                out.as_mut_ptr(),
            );
        }
        let [eta, passed, ax, ay, x, y, z] = out;
        (eta, passed, [ax, ay], [x, y, z])
    }

    /// What a microfacet of that interface, with its thin film, reflects at cosine `c`, per
    /// channel.
    pub fn opaque_reflectance(&self, c: f32) -> V3 {
        let mut out = [0.0; 3];
        // SAFETY: as in `opaque_interface`.
        unsafe {
            ffi::ref_openpbr_opaque_reflectance(self.prepared.as_ptr().cast(), c, out.as_mut_ptr());
        }
        out
    }

    /// Scales what the prepared opaque dielectric's interface reflects by `k` per channel.
    pub fn scale_opaque_reflection(&mut self, k: V3) {
        // SAFETY: `prepared` holds a prepared BSDF; `k` is 3 floats.
        unsafe {
            ffi::ref_openpbr_scale_opaque_reflection(self.prepared.as_mut_ptr().cast(), k.as_ptr());
        }
    }

    /// Scales what the prepared coat passes to the layers under it by `k` per channel, where its
    /// darkening goes.
    pub fn scale_coat_base(&mut self, k: V3) {
        // SAFETY: `prepared` holds a prepared BSDF; `k` is 3 floats.
        unsafe {
            ffi::ref_openpbr_scale_coat_base(self.prepared.as_mut_ptr().cast(), k.as_ptr());
        }
    }

    /// What scales the prepared diffuse lobes toward `wi` to the spec's non-reciprocal albedo
    /// scaling ([`layering`]).
    pub fn diffuse_view_side_scale(&self, wi: V3) -> f32 {
        // SAFETY: `prepared` holds a prepared BSDF; `wi` is 3 floats.
        unsafe {
            ffi::ref_openpbr_diffuse_view_side_scale(self.prepared.as_ptr().cast(), wi.as_ptr())
        }
    }

    /// [`Bsdf::prepare`] with channel c at wavelength `nm[c]` instead of adobe's
    /// `OpenPBR_BaseRgbWavelengths_nm`: what a thin film reflects there.
    pub fn prepare_at(&mut self, inputs: &Inputs, view: V3, nm: V3) {
        // SAFETY: as in `prepare`; `nm` holds 3 floats.
        unsafe {
            ffi::ref_openpbr_prepare_at(
                inputs,
                view.as_ptr(),
                nm.as_ptr(),
                self.prepared.as_mut_ptr().cast(),
            );
        }
    }
}

openpbr_bsdf!(
    /// `orr_lighting.openpbr` compiled by Slang to C++, with the tables as arrays.
    SlangCpu,
    slang_openpbr_inputs_size,
    slang_openpbr_prepared_size,
    slang_openpbr_prepare,
    slang_openpbr_eval,
    slang_openpbr_pdf,
    slang_openpbr_sample,
    slang_openpbr_volume,
    slang_openpbr_emission
);

/// `job(state, i)` for every i below `count` on up to the machine's parallelism threads,
/// each with its own `make()`; results in index order.
pub fn in_parallel<S, T: Send>(
    count: usize,
    make: &(impl Fn() -> S + Sync),
    job: impl Fn(&mut S, usize) -> T + Sync,
) -> Vec<T> {
    let threads = thread::available_parallelism().map_or(4, usize::from);
    let next = AtomicUsize::new(0);
    let mut out: Vec<(usize, T)> = thread::scope(|scope| {
        let handles: Vec<_> = Vec::from_fn(threads.min(count), |_| {
            scope.spawn(|| {
                let mut state = make();
                let mut done = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= count {
                        break;
                    }
                    done.push((i, job(&mut state, i)));
                }
                done
            })
        });
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("harness thread panicked"))
            .collect()
    });
    out.sort_by_key(|(i, _)| *i);
    out.into_iter().map(|(_, t)| t).collect()
}

mod ffi {
    use super::Inputs;
    use std::ffi::c_void;

    macro_rules! entry_points {
        ($($inputs_size:ident $prepared_size:ident $prepare:ident $eval:ident $pdf:ident
           $sample:ident $volume:ident $emission:ident);*) => {
            unsafe extern "C" {
                $(
                    pub(crate) fn $inputs_size() -> u32;
                    pub(crate) fn $prepared_size() -> u32;
                    pub(crate) fn $prepare(inputs: *const Inputs, view: *const f32, out: *mut c_void);
                    pub(crate) fn $eval(p: *const c_void, wi: *const f32, diffuse: *mut f32, specular: *mut f32);
                    pub(crate) fn $pdf(p: *const c_void, wi: *const f32) -> f32;
                    pub(crate) fn $sample(p: *const c_void, u: *const f32, wi: *mut f32, weight: *mut f32,
                        pdf: *mut f32, lobe: *mut u32);
                    pub(crate) fn $volume(p: *const c_void, extinction: *mut f32, albedo: *mut f32,
                        anisotropy: *mut f32);
                    pub(crate) fn $emission(p: *const c_void, out: *mut f32);
                )*
            }
        };
    }

    unsafe extern "C" {
        pub(crate) fn ref_openpbr_prepare_at(
            inputs: *const Inputs,
            view: *const f32,
            nm: *const f32,
            out: *mut c_void,
        );
    }

    entry_points!(
        ref_openpbr_inputs_size ref_openpbr_prepared_size ref_openpbr_prepare ref_openpbr_eval
            ref_openpbr_pdf ref_openpbr_sample ref_openpbr_volume ref_openpbr_emission;
        slang_openpbr_inputs_size slang_openpbr_prepared_size slang_openpbr_prepare
            slang_openpbr_eval slang_openpbr_pdf slang_openpbr_sample slang_openpbr_volume
            slang_openpbr_emission
    );

    unsafe extern "C" {
        pub(crate) fn ref_openpbr_scale_metal_multiple_scattering(p: *mut c_void, k: *const f32);
        pub(crate) fn ref_openpbr_opaque_interface(
            p: *const c_void,
            view: *const f32,
            out: *mut f32,
        );
        pub(crate) fn ref_openpbr_opaque_reflectance(p: *const c_void, c: f32, out: *mut f32);
        pub(crate) fn ref_openpbr_scale_opaque_reflection(p: *mut c_void, k: *const f32);
        pub(crate) fn ref_openpbr_scale_coat_base(p: *mut c_void, k: *const f32);
        pub(crate) fn ref_openpbr_diffuse_view_side_scale(p: *const c_void, wi: *const f32) -> f32;
    }
}
