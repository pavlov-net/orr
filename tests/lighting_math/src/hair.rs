//! orr_lighting's hair BSDF (`hair`) and orr_scene's rays at strands (`swept_intersect`) through
//! Slang's C++ target.

use std::ffi::c_void;

use orr_pack::material::Hair;

use super::V3;

/// The BSDF of a strand at one point for one view.
pub struct Strand {
    prepared: Vec<u128>,
}

/// A direction a [`Strand`] drew.
#[derive(Clone, Copy, Debug)]
pub struct StrandSample {
    pub wi: V3,
    /// Value over density.
    pub weight: V3,
    /// 0 where it drew none.
    pub pdf: f32,
    /// R, TT, TRT or the rest.
    pub lobe: u32,
}

impl Strand {
    /// `hair_prepare` of a strand of `hair` and color `color`, whose normal is `n` and which runs
    /// along `t`, seen from `view`.
    pub fn new(hair: &Hair, color: V3, n: V3, t: V3, view: V3) -> Self {
        let frame = [n[0], n[1], n[2], t[0], t[1], t[2]];
        // SAFETY: the size queries read nothing; the prepared BSDF takes `lighting_hair_size`
        // bytes, and the inputs are read at the sizes `hair_prepare` takes.
        unsafe {
            assert_eq!(ffi::lighting_hair_params_size() as usize, size_of::<Hair>());
            let mut prepared = vec![0u128; (ffi::lighting_hair_size() as usize).div_ceil(16)];
            ffi::lighting_hair_prepare(
                hair,
                color.as_ptr(),
                frame.as_ptr(),
                view.as_ptr(),
                prepared.as_mut_ptr().cast(),
            );
            Self { prepared }
        }
    }

    fn ptr(&self) -> *const c_void {
        self.prepared.as_ptr().cast()
    }

    /// Value times cosine toward `wi`, and the density it is drawn with.
    pub fn eval(&self, wi: V3) -> (V3, f32) {
        let mut value = [0.0; 3];
        // SAFETY: `prepared` holds a prepared BSDF; `wi` and `value` are 3 floats.
        let pdf = unsafe { ffi::lighting_hair_eval(self.ptr(), wi.as_ptr(), value.as_mut_ptr()) };
        (value, pdf)
    }

    /// The density alone.
    pub fn density(&self, wi: V3) -> f32 {
        // SAFETY: as in `eval`.
        unsafe { ffi::lighting_hair_density(self.ptr(), wi.as_ptr()) }
    }

    /// The light the strand returns of an even one.
    pub fn albedo(&self) -> V3 {
        let mut out = [0.0; 3];
        // SAFETY: as in `eval`.
        unsafe { ffi::lighting_hair_albedo(self.ptr(), out.as_mut_ptr()) };
        out
    }

    /// The direction drawn from `u`.
    pub fn sample(&self, u: V3) -> StrandSample {
        let mut s = StrandSample {
            wi: [0.0; 3],
            weight: [0.0; 3],
            pdf: 0.0,
            lobe: 0,
        };
        // SAFETY: as in `eval`; `u` is 3 floats.
        s.lobe = unsafe {
            ffi::lighting_hair_sample(
                self.ptr(),
                u.as_ptr(),
                s.wi.as_mut_ptr(),
                s.weight.as_mut_ptr(),
                &raw mut s.pdf,
            )
        };
        s
    }
}

/// Where the unit ray from the origin along `d` meets the sphere swept from `a` with radius `ra` to
/// `b` with radius `rb`, and the normal there.
pub fn swept_intersect(d: V3, a: V3, b: V3, ra: f32, rb: f32) -> Option<(f32, V3)> {
    let (mut t, mut n) = (0.0, [0.0; 3]);
    // SAFETY: the vectors are 3 floats each and `t` is one.
    let hit = unsafe {
        ffi::lighting_swept_intersect(
            d.as_ptr(),
            a.as_ptr(),
            b.as_ptr(),
            ra,
            rb,
            &raw mut t,
            n.as_mut_ptr(),
        )
    };
    hit.then_some((t, n))
}

mod ffi {
    use std::ffi::c_void;

    use orr_pack::material::Hair;

    unsafe extern "C" {
        pub(super) fn lighting_swept_intersect(
            d: *const f32,
            a: *const f32,
            b: *const f32,
            ra: f32,
            rb: f32,
            t: *mut f32,
            n: *mut f32,
        ) -> bool;
        pub(super) fn lighting_hair_size() -> u32;
        pub(super) fn lighting_hair_params_size() -> u32;
        pub(super) fn lighting_hair_prepare(
            m: *const Hair,
            color: *const f32,
            frame: *const f32,
            view: *const f32,
            out: *mut c_void,
        );
        pub(super) fn lighting_hair_eval(p: *const c_void, wi: *const f32, value: *mut f32) -> f32;
        pub(super) fn lighting_hair_density(p: *const c_void, wi: *const f32) -> f32;
        pub(super) fn lighting_hair_albedo(p: *const c_void, out: *mut f32);
        pub(super) fn lighting_hair_sample(
            p: *const c_void,
            u: *const f32,
            wi: *mut f32,
            weight: *mut f32,
            pdf: *mut f32,
        ) -> u32;
    }
}
