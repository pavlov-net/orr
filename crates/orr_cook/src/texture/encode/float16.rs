use half::{f16, slice::HalfFloatSliceExt};

use crate::par::prelude::*;
use crate::simd::{self, Simd, dispatch, simd};

use super::Img;

pub(super) fn encode<const CHANNELS: usize>(m: &Img) -> Vec<u8> {
    let mut out = vec![0; m.px.len() * CHANNELS * 2];
    out.par_chunks_mut(simd::PIECE * CHANNELS * 2)
        .zip(m.px.par_chunks(simd::PIECE))
        .for_each(|(dst, px)| dispatch!(simd::level(), s => pack::<_, CHANNELS>(s, px, dst)));
    out
}

#[simd]
fn pack<S: Simd, const CHANNELS: usize>(_: S, px: &[[f32; 4]], dst: &mut [u8]) {
    const TEXELS: usize = 256;
    const MAX: f32 = f16::MAX.to_f32_const();
    let mut clamped = [0.0; TEXELS * 4];
    let mut encoded = [f16::ZERO; TEXELS * 4];
    for (px, dst) in px.chunks(TEXELS).zip(dst.chunks_mut(TEXELS * CHANNELS * 2)) {
        let n = px.len() * CHANNELS;
        // A Kaiser mip can overshoot the largest finite half.
        for (p, values) in px.iter().zip(clamped[..n].as_chunks_mut::<CHANNELS>().0) {
            *values = std::array::from_fn(|c| p[c].clamp(-MAX, MAX));
        }
        encoded[..n].convert_from_f32_slice(&clamped[..n]);
        dst.copy_from_slice(bytemuck::cast_slice(&encoded[..n]));
    }
}
