//! Signed BC4 blocks fitted to values finer than the 8-bit codes their encoder reads.

use std::array;

use fearless_simd::f32x4;
use fearless_simd::prelude::*;

use super::{Img, rounded};
use crate::par::prelude::*;
use crate::simd::{self, dispatch, simd};

/// How far the search moves each endpoint from the texels' extremes, in codes.
const REACH: i32 = 2;

/// Refits `blocks`, the signed BC4 blocks of `m`'s first `CHANNELS` channels, to the values
/// themselves. A block's eight levels lie sevenths of its endpoints' distance apart, so one of
/// nearly equal texels holds them to a fourteenth of a code, where their nearest code is up to
/// half of one away: 0.2 degrees of a normal's tilt.
pub(super) fn refit<const CHANNELS: usize>(m: &Img, blocks: &mut [u8]) {
    let across = m.w.div_ceil(4) as usize;
    blocks
        .par_chunks_mut(across * CHANNELS * 8)
        .enumerate()
        .for_each(|(y, row)| dispatch!(simd::level(), s => refit_row::<_, CHANNELS>(s, m, y, row)));
}

#[simd]
fn refit_row<S: Simd, const CHANNELS: usize>(s: S, m: &Img, y: usize, row: &mut [u8]) {
    let (w, h) = (m.w as usize, m.h as usize);
    for (i, block) in row.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let (x, c) = (i / CHANNELS, i % CHANNELS);
        // Blocks past the image's edge repeat it.
        let texels = array::from_fn(|k| {
            let at = (4 * y + k / 4).min(h - 1) * w + (4 * x + k % 4).min(w - 1);
            (m.px[at][c] * 127.0).clamp(-127.0, 127.0)
        });
        if let Some(better) = fit(s, &texels, block) {
            *block = better;
        }
    }
}

/// The block of eight levels nearest `texels`, in codes, whose endpoints lie within [`REACH`] of
/// their extremes, or none where `block` is as near.
#[inline(always)]
fn fit<S: Simd>(s: S, texels: &[f32; 16], block: &[u8; 8]) -> Option<[u8; 8]> {
    let mut stored = [0.0; 16];
    bcdec_rs::bc4_float(block, &mut stored, 4, true);
    let mut best: f32 = texels
        .iter()
        .zip(stored)
        .map(|(t, v)| (t - v * 127.0).powi(2))
        .sum();
    let mut ends = None;
    let rows: [f32x4<S>; 4] = array::from_fn(|r| f32x4::from_slice(s, &texels[4 * r..4 * r + 4]));
    let top = rounded(texels.iter().copied().fold(-127.0, f32::max));
    let bottom = rounded(texels.iter().copied().fold(127.0, f32::min));
    for high in top - REACH..=(top + REACH).min(127) {
        for low in (bottom - REACH).max(-127)..=(bottom + REACH).min(high - 1) {
            let step = (high - low) as f32 / 7.0;
            let mut sum = f32x4::splat(s, 0.0);
            for t in rows {
                let level = ((high as f32 - t) / step)
                    .max(0.0)
                    .min(7.0)
                    .round_ties_even();
                let off = t - (high as f32 - level * step);
                sum += off * off;
            }
            let [p, q, r, t] = *sum;
            let error = p + q + r + t;
            if error < best {
                best = error;
                ends = Some((high, low));
            }
        }
    }
    let (high, low) = ends?;
    let step = (high - low) as f32 / 7.0;
    let codes = texels.iter().rev().fold(0u64, |codes, t| {
        let level = ((high as f32 - t) / step).clamp(0.0, 7.0).round_ties_even() as u64;
        // The endpoints' own codes come before those of the levels between them.
        let code = match level {
            0 => 0,
            7 => 1,
            between => between + 1,
        };
        codes << 3 | code
    });
    let ends =
        u64::from((high as i8).cast_unsigned()) | u64::from((low as i8).cast_unsigned()) << 8;
    Some((codes << 16 | ends).to_le_bytes())
}

#[cfg(test)]
mod tests {
    use ctt::Quality;
    use orr_pack::texture::vk;

    use super::super::{Encoding, bc};
    use super::*;
    use crate::texture::decode_blocks;

    /// Values between codes, alone in a block and beside others, the same bytes at every SIMD
    /// level.
    #[test]
    fn blocks_hold_values_between_codes() {
        let read = |code: u8| f32::from(code) * 2.0 / 255.0 - 1.0;
        let mut m = Img::new(10, 6);
        for (i, p) in m.px.iter_mut().enumerate() {
            let x = [175, 175, 80][i % 10 / 4];
            let y = 128 + u8::from(i % 10 < 4 && i % 2 == 0);
            *p = [read(x), read(y), 0.0, 1.0];
        }
        let chains = [vec![m]];
        let encoded = bc(Encoding::Bc5Snorm, Quality::Fast, &chains).unwrap();
        let (m, encoded) = (&chains[0][0], &encoded[0][0]);
        let mut blocks = encoded.clone();
        refit::<2>(m, &mut blocks);
        let texels = decode_blocks(vk::BC5_SNORM, m.w, m.h, &blocks).unwrap();
        for (got, want) in texels.px.iter().zip(&m.px) {
            for c in 0..2 {
                let off = (got[c] - want[c]).abs();
                assert!(off < 0.0006, "{got:?}, not {want:?}");
            }
        }
        for level in simd::levels() {
            let mut again = encoded.clone();
            for (y, row) in again.chunks_mut(3 * 16).enumerate() {
                dispatch!(level, s => refit_row::<_, 2>(s, m, y, row));
            }
            assert_eq!(again, blocks, "{level:?}");
        }
    }
}
