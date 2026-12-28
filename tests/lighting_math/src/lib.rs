//! orr_lighting's real-time OpenPBR BSDF (`bsdf`) through Slang's C++ target with the tables
//! compiled in, as an [`openpbr_ref::Bsdf`] the OpenPBR harness can check against
//! adobe/openpbr-bsdf. `RealTimeGpu` runs the same `bsdf` in a Vulkan
//! compute kernel with orr_lighting's `BsdfTables`.
//!
//! Directions are unit vectors in the shading frame: the normal is +z and the tangent +x.

#![allow(missing_docs, reason = "not an API")]

use std::ffi::c_void;
use std::ops::Range;

use openpbr_ref::fit::{Fit, Fitted, Settings, fit};
use openpbr_ref::materials::Material;
use openpbr_ref::report::{Counts, Results, evaluate};
use openpbr_ref::spec::Spec;
use openpbr_ref::{Bsdf, Eval, Inputs, Lobe, Sample, Volume};
use orr_math::Vec3;
use shader_math::stats::Rng;

/// `gpu/` compiled to SPIR-V: `bsdf_cases` runs the same calls with heap LUTs.
pub mod gpu {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}

mod hair;
mod real_time_gpu;

pub use hair::{Strand, StrandSample, swept_intersect};
pub use real_time_gpu::{MAX_MATERIALS, RealTimeGpu};

type V3 = [f32; 3];

/// Directional albedo from the view, by kind (`LobeAlbedo`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LobeAlbedo {
    pub diffuse: V3,
    pub specular: V3,
    pub transmission: V3,
    pub subsurface: V3,
}

/// The OpenPBR harness's gates on `candidate` against adobe's reference changed to follow the spec
/// ([`Spec`]). The spec's layering weights a diffuse base under a specular layer or a thin film by
/// the view alone, part of an anisotropic metal's multiple scattering by what single scattering
/// loses toward the view, and rough glass by the view to return multiple scattering, so materials
/// with one of them are not held to reciprocity.
pub fn evaluate_against_spec<C: Bsdf>(
    name: &str,
    candidate: impl Fn() -> C + Sync,
    counts: Counts,
) -> Results {
    let mut results = evaluate(name, candidate, Spec::new, false, counts);
    for m in &mut results.materials {
        let i = &m.material.inputs;
        let diffuse = i.base_metalness < 1.0
            && i.transmission_weight < 1.0
            && (i.base_weight > 0.0 && i.base_color != [0.0; 3]
                || i.geometry_thin_walled != 0 && i.subsurface_weight > 0.0);
        let grooved = i.base_metalness > 0.0 && i.specular_roughness_anisotropy > 0.0;
        let passed = i.base_metalness < 1.0
            && (i.transmission_weight > 0.0 || i.subsurface_weight > 0.0)
            && i.geometry_thin_walled == 0
            && i.specular_roughness > 0.0;
        if grooved || passed || diffuse && (i.specular_weight > 0.0 || i.thin_film_weight > 0.0) {
            m.material.reciprocal = false;
        }
    }
    results
}

/// The real-time BSDF, prepared once per material and view.
pub struct RealTime {
    prepared: Vec<u128>,
    collapse: bool,
    coefficients: Option<[f32; COEFFICIENTS]>,
}

/// The number of fitted coefficients in `bsdf` (`BsdfFit`).
pub const COEFFICIENTS: usize = 7;

/// The names of the fitted constants, in `BsdfFit` order.
pub const COEFFICIENT_NAMES: [&str; COEFFICIENTS] = [
    "FOLD_COAT",
    "FOLD_COAT_SLOPE",
    "FOLD_FUZZ",
    "METAL_COS",
    "METAL_COS_VIEW",
    "METAL_ESCAPE",
    "METAL_NEAR",
];

/// The coefficients the fit starts from: the collapse puts all of the coat's and fuzz's
/// albedo on the specular lobe's shape, and all of a metal's multiple scattering goes on the cosine
/// lobe. At roughness 1 that light takes the average Fresnel squared, as the reference's own lobe
/// does: the Schlick Fresnel at cosine 1 - 21^(-1/5) is its average, and q is 1.
pub const START: [f32; COEFFICIENTS] = [1.0, 0.0, 1.0, 0.45605, 0.0, 0.0, 0.0];

/// The coefficients of a metal's Fresnel factor.
const METAL_FRESNEL: Range<usize> = 3..6;
const METAL_NEAR: Range<usize> = 6..7;

/// The fit `bsdf.slang` holds, to the spec's reference (`openpbr_ref::spec`), each part on top of the
/// last: where a white metal's light goes, then a metal's Fresnel factor, both by absolute errors
/// and albedo so that rough metals keep the right energy, then the collapse of the layers over the
/// harness grid. The errors it gives are over the grid.
pub fn fit_to_spec() -> Fitted {
    let from =
        |start: &[f32], settings: &Settings| fit(Fitting::collapsed, Spec::new, start, settings);
    // Metals of each F0 and edge tint at roughness 0.3 to 1. Smoother ones reflect into too narrow a
    // lobe for the directions to measure.
    let metals = |start: &[f32], free: Range<usize>, albedo_weight: f64, colors: &[(V3, V3)]| {
        let materials = colors
            .iter()
            .flat_map(|&(base_color, specular_color)| {
                (3..=10).map(move |r| Material {
                    name: "metal",
                    inputs: Inputs {
                        base_metalness: 1.0,
                        base_color,
                        specular_color,
                        specular_roughness: r as f32 / 10.0,
                        ..Inputs::default()
                    },
                    delta: false,
                    reciprocal: true,
                })
            })
            .collect();
        from(
            start,
            &Settings {
                materials,
                directions: 6_000,
                floor: 1.0,
                albedo_weight,
                free,
                ..Settings::default()
            },
        )
        .coefficients
    };
    let near = metals(&START, METAL_NEAR, 0.2, &[([1.0; 3], [1.0; 3])]);
    let fresnel = metals(
        &near,
        METAL_FRESNEL,
        10.0,
        &[([0.9, 0.6, 0.3], [1.0; 3]), ([0.95, 0.8, 0.5], [0.8; 3])],
    );
    let fitted = from(
        &fresnel,
        &Settings {
            free: 0..METAL_FRESNEL.start,
            ..Settings::default()
        },
    );
    let first = from(
        &START,
        &Settings {
            max_iterations: 0,
            ..Settings::default()
        },
    );
    Fitted {
        start: first.start,
        start_cost: first.start_cost,
        start_errors: first.start_errors,
        ..fitted
    }
}

/// The values `bsdf_prepare` uses.
pub fn fitted_constants() -> [f32; COEFFICIENTS] {
    let mut c = [0.0; COEFFICIENTS];
    // SAFETY: the output holds `COEFFICIENTS` floats, the count `bsdf_cpu` writes
    // (`Fitting::collapsed` checks it).
    unsafe { ffi::lighting_bsdf_fit_constants(c.as_mut_ptr()) };
    c
}

impl RealTime {
    pub fn new() -> Self {
        Self::with_collapse(false)
    }

    /// `Bsdf.density` toward `wi`.
    pub fn density(&self, wi: V3) -> f32 {
        // SAFETY: as in `eval`.
        unsafe { ffi::lighting_bsdf_density(self.ptr(), wi.as_ptr()) }
    }

    /// Sets `Bsdf.walk_apart` on the prepared BSDF, as a path does where its vertex walks: the
    /// walk lobe's light then comes only by the draws that start walks.
    pub fn walk_apart(&mut self) {
        // SAFETY: `prepared` holds a prepared BSDF.
        unsafe { ffi::lighting_bsdf_walk_apart(self.prepared.as_mut_ptr().cast()) };
    }

    /// Prepares `inputs` as light of wavelength `nm` meets it.
    pub fn prepare_at(&mut self, inputs: &Inputs, view: V3, nm: f32) {
        // SAFETY: as in `prepare`.
        unsafe {
            ffi::lighting_bsdf_prepare_at(
                inputs,
                view.as_ptr(),
                nm,
                self.prepared.as_mut_ptr().cast(),
            );
        };
    }

    /// Prepares `inputs` at shading normal `normal` where the geometric normal is +z, in whose
    /// frame every direction then is.
    pub fn prepare_tilted(&mut self, inputs: &Inputs, normal: V3, view: V3) {
        // SAFETY: as in `prepare`; `normal` is 3 floats.
        unsafe {
            ffi::lighting_bsdf_prepare_tilted(
                inputs,
                normal.as_ptr(),
                view.as_ptr(),
                self.prepared.as_mut_ptr().cast(),
            );
        };
    }

    /// Prepares every material through `bsdf_collapse` first.
    pub fn collapsed() -> Self {
        Self::with_collapse(true)
    }

    /// [`RealTime::collapsed`] with `coefficients` in place of the fitted constants.
    pub fn collapsed_with(coefficients: [f32; COEFFICIENTS]) -> Self {
        Self {
            coefficients: Some(coefficients),
            ..Self::collapsed()
        }
    }

    fn with_collapse(collapse: bool) -> Self {
        // SAFETY: the size queries read nothing.
        let (inputs, prepared) =
            unsafe { (ffi::lighting_bsdf_inputs_size(), ffi::lighting_bsdf_size()) };
        assert_eq!(
            inputs as usize,
            size_of::<Inputs>(),
            "bsdf_cpu lays out Inputs differently from the generated struct"
        );
        let mut bsdf = Self {
            prepared: vec![0; (prepared as usize).div_ceil(16)],
            collapse,
            coefficients: None,
        };
        bsdf.prepare(&Inputs::default(), [0.0, 0.0, 1.0]);
        bsdf
    }

    fn ptr(&self) -> *const c_void {
        self.prepared.as_ptr().cast()
    }

    /// `Bsdf.albedo`: the estimates that choose lobes and feed guides.
    pub fn albedo(&self) -> LobeAlbedo {
        let mut out = [0.0f32; 12];
        // SAFETY: `prepared` holds a prepared BSDF; the output is 12 floats.
        unsafe { ffi::lighting_bsdf_albedo(self.ptr(), out.as_mut_ptr()) };
        let part = |i: usize| [out[i], out[i + 1], out[i + 2]];
        LobeAlbedo {
            diffuse: part(0),
            specular: part(3),
            transmission: part(6),
            subsurface: part(9),
        }
    }

    /// The emission of `inputs`, which this was prepared from, through the coat and fuzz
    /// (`Bsdf.emission_layer`).
    pub fn emission(&self, inputs: &Inputs) -> V3 {
        let mut e = [0.0; 3];
        // SAFETY: as in `albedo`; the output is 3 floats.
        unsafe { ffi::lighting_bsdf_emission(inputs, self.ptr(), e.as_mut_ptr()) };
        e
    }

    /// `Bsdf.specular_only`.
    pub fn specular_only(&self) -> bool {
        // SAFETY: as in `albedo`.
        unsafe { ffi::lighting_bsdf_specular_only(self.ptr()) != 0 }
    }

    /// The lobe `Bsdf.sample` draws from `u` (`BsdfSample.component`).
    pub fn sample_component(&self, u: V3) -> u32 {
        // SAFETY: as in `albedo`; `u` is 3 floats.
        unsafe { ffi::lighting_bsdf_sample_component(self.ptr(), u.as_ptr()) }
    }

    /// `Bsdf.delta_value`: BSDF x cos and the probability of drawing it.
    pub fn delta_value(&self, component: u32, wi: V3) -> (V3, f32) {
        let (mut value, mut chance) = ([0.0f32; 3], 0.0f32);
        // SAFETY: as in `albedo`; `wi` and `value` are 3 floats.
        unsafe {
            ffi::lighting_bsdf_delta_value(
                self.ptr(),
                component,
                wi.as_ptr(),
                value.as_mut_ptr(),
                &raw mut chance,
            );
        };
        (value, chance)
    }

    /// `Bsdf.straight_on`: the weight of a path that goes on along `wi` and the share of it that
    /// strays, where one does.
    pub fn straight_on(&self, wi: V3) -> Option<(V3, f32)> {
        let (mut weight, mut stray) = ([0.0f32; 3], 0.0f32);
        // SAFETY: as in `albedo`; `wi` and `weight` are 3 floats.
        let drawn = unsafe {
            ffi::lighting_bsdf_straight_on(
                self.ptr(),
                wi.as_ptr(),
                weight.as_mut_ptr(),
                &raw mut stray,
            )
        };
        (drawn != 0).then_some((weight, stray))
    }

    /// `Bsdf.subsurface_entry`.
    pub fn subsurface_entry(&self, u: V3) -> Option<Sample> {
        // SAFETY: as in `albedo`.
        sample_with(|wi, weight, pdf, lobe| unsafe {
            ffi::lighting_bsdf_subsurface_entry(self.ptr(), u.as_ptr(), wi, weight, pdf, lobe);
        })
    }

    /// The weight and density of a draw of `subsurface_entry` toward `wi`, which is not delta.
    pub fn walk_toward(&self, wi: V3) -> (V3, f32) {
        let (mut weight, mut pdf) = ([0.0f32; 3], 0.0f32);
        // SAFETY: as in `albedo`; `wi` and `weight` are 3 floats.
        unsafe {
            ffi::lighting_bsdf_walk_toward(
                self.ptr(),
                wi.as_ptr(),
                weight.as_mut_ptr(),
                &raw mut pdf,
            );
        };
        (weight, pdf)
    }
}

/// A camera path's weight over a light path's for the sample `u` draws from `view`.
pub fn camera_weight(inputs: &Inputs, view: V3, u: V3) -> f32 {
    // SAFETY: `view` and `u` are 3 floats.
    unsafe { ffi::lighting_bsdf_camera_weight(inputs, view.as_ptr(), u.as_ptr()) }
}

/// `bsdf_straight_transmission` of the material along `wi`.
pub fn straight_transmission(inputs: &Inputs, wi: V3) -> V3 {
    let mut t = [0.0; 3];
    // SAFETY: `wi` and the output are 3 floats.
    unsafe { ffi::lighting_bsdf_straight_transmission(inputs, wi.as_ptr(), t.as_mut_ptr()) };
    t
}

/// `bsdf_subsurface_volume` of the material.
pub fn subsurface_volume(inputs: &Inputs) -> Volume {
    let mut v = Volume::default();
    // SAFETY: the outputs are 3, 3 and 1 floats.
    unsafe {
        ffi::lighting_bsdf_volume(
            inputs,
            v.extinction.as_mut_ptr(),
            v.albedo.as_mut_ptr(),
            &raw mut v.anisotropy,
        );
    };
    v
}

impl Default for RealTime {
    fn default() -> Self {
        Self::new()
    }
}

fn sample_with(call: impl FnOnce(*mut f32, *mut f32, *mut f32, *mut u32)) -> Option<Sample> {
    let (mut wi, mut weight, mut pdf, mut lobe) = ([0.0; 3], [0.0; 3], 0.0, 0);
    call(
        wi.as_mut_ptr(),
        weight.as_mut_ptr(),
        &raw mut pdf,
        &raw mut lobe,
    );
    (pdf > 0.0).then_some(Sample {
        wi,
        weight,
        pdf,
        lobe: Lobe(lobe),
    })
}

impl Bsdf for RealTime {
    fn prepare(&mut self, inputs: &Inputs, view: V3) {
        if let Some(c) = self.coefficients {
            // SAFETY: `prepared` has the size the library reports, 16-byte aligned; the
            // coefficients are `COEFFICIENTS` floats.
            unsafe {
                ffi::lighting_bsdf_prepare_fit(
                    inputs,
                    view.as_ptr(),
                    c.as_ptr(),
                    self.prepared.as_mut_ptr().cast(),
                );
            }
            return;
        }
        // SAFETY: `prepared` has the size the library reports, 16-byte aligned.
        unsafe {
            ffi::lighting_bsdf_prepare(
                inputs,
                view.as_ptr(),
                u32::from(self.collapse),
                self.prepared.as_mut_ptr().cast(),
            );
        };
    }

    fn eval(&self, wi: V3) -> Eval {
        let mut e = Eval::default();
        // SAFETY: `prepared` holds a prepared BSDF; the outputs are 3 floats each.
        unsafe {
            ffi::lighting_bsdf_eval(
                self.ptr(),
                wi.as_ptr(),
                e.diffuse.as_mut_ptr(),
                e.specular.as_mut_ptr(),
            );
        };
        e
    }

    fn pdf(&self, wi: V3) -> f32 {
        // SAFETY: as in `eval`.
        unsafe { ffi::lighting_bsdf_pdf(self.ptr(), wi.as_ptr()) }
    }

    fn sample(&self, u: V3) -> Option<Sample> {
        // SAFETY: as in `eval`.
        sample_with(|wi, weight, pdf, lobe| unsafe {
            ffi::lighting_bsdf_sample(self.ptr(), u.as_ptr(), wi, weight, pdf, lobe);
        })
    }
}

/// The real-time BSDF as the fitting harness's candidate: prepared up to `Bsdf.finish`, then
/// evaluated at any coefficients with forward derivatives along each.
pub struct Fitting {
    layered: Vec<u128>,
    layers: Vec<u128>,
}

impl Fitting {
    /// Prepares every material through `bsdf_collapse` first, which is where the
    /// coefficients act.
    pub fn collapsed() -> Self {
        // SAFETY: the queries read nothing.
        let (n, bsdf, layers) = unsafe {
            (
                ffi::lighting_bsdf_fit_coefficients(),
                ffi::lighting_bsdf_size(),
                ffi::lighting_bsdf_layers_size(),
            )
        };
        assert_eq!(n as usize, COEFFICIENTS, "bsdf_cpu fits a different count");
        Self {
            layered: vec![0; (bsdf as usize).div_ceil(16)],
            layers: vec![0; (layers as usize).div_ceil(16)],
        }
    }
}

impl Fit for Fitting {
    fn coefficients(&self) -> usize {
        COEFFICIENTS
    }

    fn prepare(&mut self, inputs: &Inputs, view: V3) {
        // SAFETY: the buffers have the sizes the library reports, 16-byte aligned.
        unsafe {
            ffi::lighting_bsdf_fit_prepare(
                inputs,
                view.as_ptr(),
                self.layered.as_mut_ptr().cast(),
                self.layers.as_mut_ptr().cast(),
            );
        }
    }

    fn eval(
        &self,
        coefficients: &[f32],
        wi: V3,
        d_eval: &mut [V3],
        d_pdf: &mut [f32],
    ) -> (V3, f32) {
        assert!(
            coefficients.len() == COEFFICIENTS
                && d_eval.len() == COEFFICIENTS
                && d_pdf.len() == COEFFICIENTS
        );
        let (mut eval, mut pdf) = ([0.0; 3], 0.0);
        // SAFETY: the buffers hold a prepared BSDF and its layers; the slices have the
        // lengths the library writes.
        unsafe {
            ffi::lighting_bsdf_fit_eval(
                self.layered.as_ptr().cast(),
                self.layers.as_ptr().cast(),
                coefficients.as_ptr(),
                wi.as_ptr(),
                eval.as_mut_ptr(),
                &raw mut pdf,
                d_eval.as_mut_ptr().cast(),
                d_pdf.as_mut_ptr(),
            );
        }
        (eval, pdf)
    }
}

/// Random parameters at their limits (0, 1 or uniform), seen from a random view; case `i`
/// puts every fifth view in the surface plane, every fifth just above and every fifth just
/// below it.
pub fn edge_case(rng: &mut Rng, i: usize) -> (Inputs, V3) {
    fn unit(rng: &mut Rng) -> f32 {
        match rng.next_u32() % 4 {
            0 => 0.0,
            1 => 1.0,
            _ => rng.f32(),
        }
    }
    fn color(rng: &mut Rng) -> V3 {
        [unit(rng), unit(rng), unit(rng)]
    }
    let angle = rng.range(0.0, std::f32::consts::TAU);
    let inputs = Inputs {
        base_weight: unit(rng),
        base_color: color(rng),
        base_diffuse_roughness: unit(rng),
        base_metalness: unit(rng),
        subsurface_weight: unit(rng),
        subsurface_color: color(rng),
        subsurface_scatter_anisotropy: rng.range(-1.0, 1.0),
        specular_weight: unit(rng),
        specular_color: color(rng),
        specular_roughness: unit(rng),
        specular_roughness_anisotropy: unit(rng),
        specular_ior: [1.0, 1.0001, 1.5, 3.0][(rng.next_u32() % 4) as usize],
        specular_rotation: [angle.cos(), angle.sin()],
        coat_weight: unit(rng),
        coat_color: color(rng),
        coat_roughness: unit(rng),
        coat_roughness_anisotropy: unit(rng),
        coat_ior: [1.0, 1.6, 3.0][(rng.next_u32() % 3) as usize],
        coat_darkening: unit(rng),
        fuzz_weight: unit(rng),
        fuzz_color: color(rng),
        fuzz_roughness: unit(rng),
        transmission_weight: unit(rng),
        transmission_color: color(rng),
        thin_film_weight: unit(rng),
        thin_film_thickness: unit(rng),
        emission_luminance: 10.0,
        geometry_thin_walled: rng.next_u32() % 2,
        exterior_ior: [1.0, 1.33, 2.0][(rng.next_u32() % 3) as usize],
        ..Inputs::default()
    };
    let mut view = rng.unit();
    match i % 5 {
        0 => view[2] = 0.0,
        1 => view[2] = 1e-7,
        2 => view[2] = -1e-6,
        _ => {}
    }
    (inputs, Vec3::from(view).normalize().to_array())
}

/// A random light direction, one in four in the surface plane.
pub fn edge_direction(rng: &mut Rng) -> V3 {
    let wi = rng.unit();
    if rng.next_u32().is_multiple_of(4) {
        Vec3::new(wi[0], wi[1], 0.0).normalize().to_array()
    } else {
        wi
    }
}

/// `rough_way_in`: a way into a dielectric of GGX `alpha` along the frame's x and y and IOR `ior`
/// for light along `s`, in a frame whose z points out of the medium, with a share `even` of the
/// draws even over the hemisphere below; the direction and its density.
pub fn rough_way_in(alpha: [f32; 2], ior: f32, s: V3, u: [f32; 3], even: f32) -> (V3, f32) {
    let (mut r, mut pdf) = ([0.0; 3], 0.0);
    // SAFETY: `alpha` is 2 floats, `s`, `u` and `r` 3.
    unsafe {
        ffi::lighting_rough_way_in(
            alpha.as_ptr(),
            ior,
            s.as_ptr(),
            u.as_ptr(),
            even,
            r.as_mut_ptr(),
            &raw mut pdf,
        );
    }
    (r, pdf)
}

/// `dispersed_ior`: OpenPBR's IOR at `nm` for `ior` at 587.6 nm and Abbe number `abbe` over
/// `scale`.
pub fn dispersed_ior(ior: f32, scale: f32, abbe: f32, nm: f32) -> f32 {
    // SAFETY: plain values in and out.
    unsafe { ffi::lighting_dispersed_ior(ior, scale, abbe, nm) }
}

/// `transmitted_phase`: what the Henyey-Greenstein phase function of anisotropy `g` sends out of a
/// medium of `ior` through a smooth plane, for light traveling at cosine `into` to its normal.
pub fn transmitted_phase(g: f32, into: f32, ior: f32) -> f32 {
    // SAFETY: plain values in and out.
    unsafe { ffi::lighting_transmitted_phase(g, into, ior) }
}

/// `film_reflectance`: the reflectance of a film of IOR `eta_film` and `thickness_nm` lit at
/// cosine `cos_i` from a medium of IOR `eta_exterior`, over a dielectric of IOR `eta_base` and over
/// a metal of reflectance `f0` and F82 tint `f82`, integrated over each channel's color matching
/// function.
pub fn film_reflectance(
    cos_i: f32,
    eta_exterior: f32,
    eta_film: f32,
    eta_base: f32,
    [f0, f82]: [V3; 2],
    thickness_nm: f32,
) -> [V3; 2] {
    let colors = [f0, f82];
    let mut out = [[0.0f32; 3]; 2];
    // SAFETY: `colors` holds 6 floats and `out` 6, as the entry point reads and writes.
    unsafe {
        ffi::lighting_film_reflectance(
            cos_i,
            eta_exterior,
            eta_film,
            eta_base,
            colors.as_ptr().cast(),
            thickness_nm,
            out.as_mut_ptr().cast(),
        );
    }
    out
}

/// `spectral_transfer` of the wavelengths `sample_wavelengths` draws from `u`, each
/// wavelength's estimate scaled per channel by `weight`, a row of 4 per channel: the weight of
/// each channel.
pub fn spectral_transfer(u: f32, weight: [[f32; 4]; 3]) -> V3 {
    let mut out = [0.0f32; 3];
    // SAFETY: `weight` holds 12 floats and `out` 3, as the entry point reads and writes.
    unsafe { ffi::lighting_spectral_transfer(u, weight.as_ptr().cast(), out.as_mut_ptr()) };
    out
}

/// Every component finite and at least 0.
pub fn finite_non_negative(v: V3) -> bool {
    v.iter().all(|x| x.is_finite() && *x >= 0.0)
}

mod ffi {
    use super::Inputs;
    use std::ffi::c_void;

    unsafe extern "C" {
        pub(crate) fn lighting_bsdf_inputs_size() -> u32;
        pub(crate) fn lighting_bsdf_camera_weight(
            inputs: *const Inputs,
            view: *const f32,
            u: *const f32,
        ) -> f32;
        pub(crate) fn lighting_bsdf_size() -> u32;
        pub(crate) fn lighting_bsdf_prepare(
            inputs: *const Inputs,
            view: *const f32,
            collapse: u32,
            out: *mut c_void,
        );
        pub(crate) fn lighting_bsdf_prepare_at(
            inputs: *const Inputs,
            view: *const f32,
            nm: f32,
            out: *mut c_void,
        );
        pub(crate) fn lighting_bsdf_prepare_tilted(
            inputs: *const Inputs,
            normal: *const f32,
            view: *const f32,
            out: *mut c_void,
        );
        pub(crate) fn lighting_bsdf_eval(
            p: *const c_void,
            wi: *const f32,
            diffuse: *mut f32,
            specular: *mut f32,
        );
        pub(crate) fn lighting_bsdf_pdf(p: *const c_void, wi: *const f32) -> f32;
        pub(crate) fn lighting_bsdf_density(p: *const c_void, wi: *const f32) -> f32;
        pub(crate) fn lighting_bsdf_specular_only(p: *const c_void) -> u32;
        pub(crate) fn lighting_bsdf_walk_apart(p: *mut c_void);
        pub(crate) fn lighting_bsdf_sample(
            p: *const c_void,
            u: *const f32,
            wi: *mut f32,
            weight: *mut f32,
            pdf: *mut f32,
            lobe: *mut u32,
        );
        pub(crate) fn lighting_bsdf_straight_on(
            p: *const c_void,
            wi: *const f32,
            weight: *mut f32,
            stray: *mut f32,
        ) -> u32;
        pub(crate) fn lighting_bsdf_subsurface_entry(
            p: *const c_void,
            u: *const f32,
            wi: *mut f32,
            weight: *mut f32,
            pdf: *mut f32,
            lobe: *mut u32,
        );
        pub(crate) fn lighting_bsdf_walk_toward(
            p: *const c_void,
            wi: *const f32,
            weight: *mut f32,
            pdf: *mut f32,
        );
        pub(crate) fn lighting_bsdf_sample_component(p: *const c_void, u: *const f32) -> u32;
        pub(crate) fn lighting_bsdf_delta_value(
            p: *const c_void,
            component: u32,
            wi: *const f32,
            value: *mut f32,
            chance: *mut f32,
        );
        pub(crate) fn lighting_dispersed_ior(ior: f32, scale: f32, abbe: f32, nm: f32) -> f32;
        pub(crate) fn lighting_rough_way_in(
            alpha: *const f32,
            ior: f32,
            s: *const f32,
            u: *const f32,
            even: f32,
            r: *mut f32,
            pdf: *mut f32,
        );
        pub(crate) fn lighting_spectral_transfer(u: f32, weight: *const f32, out: *mut f32);
        pub(crate) fn lighting_transmitted_phase(g: f32, into: f32, ior: f32) -> f32;
        pub(crate) fn lighting_film_reflectance(
            cos_i: f32,
            eta_exterior: f32,
            eta_film: f32,
            eta_base: f32,
            colors: *const f32,
            thickness_nm: f32,
            out: *mut f32,
        );
        pub(crate) fn lighting_bsdf_albedo(p: *const c_void, out: *mut f32);
        pub(crate) fn lighting_bsdf_emission(m: *const Inputs, p: *const c_void, out: *mut f32);
        pub(crate) fn lighting_bsdf_fit_coefficients() -> u32;
        pub(crate) fn lighting_bsdf_layers_size() -> u32;
        pub(crate) fn lighting_bsdf_fit_constants(out: *mut f32);
        pub(crate) fn lighting_bsdf_fit_prepare(
            inputs: *const Inputs,
            view: *const f32,
            out: *mut c_void,
            layers: *mut c_void,
        );
        pub(crate) fn lighting_bsdf_prepare_fit(
            inputs: *const Inputs,
            view: *const f32,
            fit: *const f32,
            out: *mut c_void,
        );
        pub(crate) fn lighting_bsdf_fit_eval(
            layered: *const c_void,
            layers: *const c_void,
            fit: *const f32,
            wi: *const f32,
            eval: *mut f32,
            pdf: *mut f32,
            d_eval: *mut f32,
            d_pdf: *mut f32,
        );
        pub(crate) fn lighting_bsdf_straight_transmission(
            inputs: *const Inputs,
            wi: *const f32,
            out: *mut f32,
        );
        pub(crate) fn lighting_bsdf_volume(
            inputs: *const Inputs,
            extinction: *mut f32,
            albedo: *mut f32,
            anisotropy: *mut f32,
        );
    }
}
