use fearless_simd::prelude::*;

use crate::par::prelude::*;
use crate::simd::{self, dispatch, simd};

use super::{Img, unorm8};

pub(super) fn encode<const CHANNELS: usize, const BYTES: usize>(m: &Img) -> Vec<u8> {
    let mut out = vec![0; m.px.len() * CHANNELS * BYTES];
    out.par_chunks_mut(simd::PIECE * CHANNELS * BYTES)
        .zip(m.px.par_chunks(simd::PIECE))
        .for_each(|(dst, px)| {
            dispatch!(simd::level(), s => pack::<_, CHANNELS, BYTES>(s, px, dst));
        });
    out
}

#[simd]
fn pack<S: Simd, const CHANNELS: usize, const BYTES: usize>(s: S, px: &[[f32; 4]], dst: &mut [u8]) {
    let texels = S::u8s::LEN / (CHANNELS * BYTES);
    let (blocks, tail) = px.split_at(px.len() / texels * texels);
    let (dst, tail_dst) = dst.split_at_mut(blocks.len() * CHANNELS * BYTES);
    for (block, out) in blocks
        .chunks_exact(texels)
        .zip(dst.chunks_exact_mut(S::u8s::LEN))
    {
        let block = block.as_flattened();
        let step = S::f32s::LEN * 4 / CHANNELS;
        let lo = pack16::<S, CHANNELS, BYTES>(s, &block[..2 * step]);
        if BYTES == 1 {
            let hi = pack16::<S, CHANNELS, BYTES>(s, &block[2 * step..]);
            lo.relaxed_narrow(hi).store_slice(out);
        } else {
            lo.to_bytes().store_slice(out);
        }
    }
    for (out, &v) in tail_dst
        .as_chunks_mut::<BYTES>()
        .0
        .iter_mut()
        .zip(tail.iter().flat_map(|p| &p[..CHANNELS]))
    {
        if BYTES == 1 {
            out[0] = unorm8(v);
        } else {
            out.copy_from_slice(&((v.clamp(0.0, 1.0) * 65535.0).round() as u16).to_le_bytes());
        }
    }
}

#[inline(always)]
fn pack16<S: Simd, const CHANNELS: usize, const BYTES: usize>(s: S, block: &[f32]) -> S::u16s {
    let mid = S::f32s::LEN * 4 / CHANNELS;
    let a = codes::<S, CHANNELS, BYTES>(s, &block[..mid]);
    let b = codes::<S, CHANNELS, BYTES>(s, &block[mid..]);
    a.relaxed_narrow(b)
}

#[inline(always)]
fn codes<S: Simd, const CHANNELS: usize, const BYTES: usize>(s: S, block: &[f32]) -> S::u32s {
    let len = S::f32s::LEN;
    let a = S::f32s::from_slice(s, &block[..len]);
    let values = match CHANNELS {
        1 => {
            let b = S::f32s::from_slice(s, &block[len..2 * len]);
            let c = S::f32s::from_slice(s, &block[2 * len..3 * len]);
            let d = S::f32s::from_slice(s, &block[3 * len..]);
            a.unzip_low(b).unzip_low(c.unzip_low(d))
        }
        2 => {
            let b = S::f32s::from_slice(s, &block[len..]);
            let pairs =
                S::u64s::from_bytes(a.to_bytes()).unzip_low(S::u64s::from_bytes(b.to_bytes()));
            S::f32s::from_bytes(pairs.to_bytes())
        }
        _ => a,
    };
    // Select zero for NaN to match the scalar integer cast.
    let nonnegative = values.simd_gt(0.0).select(values, S::f32s::splat(s, 0.0));
    let max = if BYTES == 1 { 255.0 } else { 65535.0 };
    (nonnegative.min(1.0) * max)
        .round()
        .to_int::<S::i32s>()
        .cast_unsigned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DataFormat;
    use crate::texture::encode::raw;

    fn check<const CHANNELS: usize, const BYTES: usize>(format: DataFormat) {
        let max = if BYTES == 1 { 255 } else { 65535 };
        let px = [
            [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0],
            [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0],
            [f32::NEG_INFINITY, f32::NAN, f32::INFINITY, 2.0],
            [-0.25, 1.25, 0.0, f32::NAN],
        ]
        .into_iter()
        .chain((0..max).map(|i| {
            let halfway = (i as f32 + 0.5) / max as f32;
            [
                halfway.next_down(),
                halfway,
                halfway.next_up(),
                (max as f32 - 0.5 - i as f32) / max as f32,
            ]
        }))
        .collect::<Vec<_>>();

        let want: Vec<u8> = px
            .iter()
            .flat_map(|p| &p[..CHANNELS])
            .flat_map(|v| {
                let code = (v.clamp(0.0, 1.0) * max as f32).round() as u16;
                code.to_le_bytes().into_iter().take(BYTES)
            })
            .collect();

        for level in simd::test_levels() {
            for len in [0, 1, 17, px.len()] {
                let mut got = vec![0; len * CHANNELS * BYTES];
                dispatch!(level, s => pack::<_, CHANNELS, BYTES>(s, &px[..len], &mut got));
                assert!(
                    got == want[..got.len()],
                    "{format:?} at {level:?} with {len} texels"
                );
            }
        }
        let img = Img::of(px.len() as u32, 1, px);
        assert!(raw(format, &img) == want, "raw encoder for {format:?}");
    }

    #[test]
    fn unorm_packing_matches_scalar_at_code_boundaries() {
        check::<1, 1>(DataFormat::R8);
        check::<2, 1>(DataFormat::Rg8);
        check::<4, 1>(DataFormat::Rgba8);
        check::<1, 2>(DataFormat::R16);
        check::<2, 2>(DataFormat::Rg16);
        check::<4, 2>(DataFormat::Rgba16);
    }
}
