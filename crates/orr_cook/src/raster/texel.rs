//! Texel formats of raster layers, the $2 \times 2$ reductions and value ranges.

use fearless_simd::prelude::*;
use orr_color::{srgb8_decode, srgb8_decode_fixed, srgb8_encode_fixed};
use orr_pack::raster::RasterLayer;
use orr_pack::texture::vk;
use serde::Deserialize;

use crate::Result;
use crate::simd::{self, dispatch, simd};
use crate::texture::Img;

/// Texel format of a raster input. RGB8 is stored as RGBA8 with alpha 255.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RasterFormat {
    /// One 32-bit float.
    R32f,
    /// One 16-bit unsigned normalized integer.
    R16,
    /// One 8-bit unsigned normalized integer.
    R8,
    /// Two 8-bit unsigned normalized integers.
    Rg8,
    /// Three 8-bit unsigned normalized integers.
    Rgb8,
    /// Four 8-bit unsigned normalized integers.
    Rgba8,
}

impl RasterFormat {
    /// Bytes per input texel.
    pub(super) fn bytes(self) -> usize {
        match self {
            Self::R8 => 1,
            Self::R16 | Self::Rg8 => 2,
            Self::Rgb8 => 3,
            Self::R32f | Self::Rgba8 => 4,
        }
    }

    pub(super) fn stored(self) -> Texel {
        match self {
            Self::R32f => Texel::R32f,
            Self::R16 => Texel::R16,
            Self::R8 => Texel::R8,
            Self::Rg8 => Texel::Rg8,
            Self::Rgb8 | Self::Rgba8 => Texel::Rgba8,
        }
    }

    /// Input texels to stored texels, appended to `out`.
    pub(super) fn expand(self, src: &[u8], out: &mut Vec<u8>) {
        if self == Self::Rgb8 {
            let start = out.len();
            out.resize(start + src.len() / 3 * 4, 0);
            dispatch!(simd::level(), s => expand_rgb(s, src, &mut out[start..]));
        } else {
            out.extend_from_slice(src);
        }
    }

    /// Widens `range` to the finite channel values of input texels, UNORM normalized.
    pub(super) fn range(self, src: &[u8], range: &mut [f32; 2]) {
        let mut add = |v: f32| {
            if v.is_finite() {
                range[0] = range[0].min(v);
                range[1] = range[1].max(v);
            }
        };
        match self {
            Self::R32f => src
                .as_chunks::<4>()
                .0
                .iter()
                .for_each(|b| add(f32::from_le_bytes(*b))),
            Self::R16 => src
                .as_chunks::<2>()
                .0
                .iter()
                .for_each(|b| add(f32::from(u16::from_le_bytes(*b)) / 65535.0)),
            _ => {
                let (mut lo, mut hi) = (u8::MAX, u8::MIN);
                for &b in src {
                    lo = lo.min(b);
                    hi = hi.max(b);
                }
                if !src.is_empty() {
                    add(f32::from(lo) / 255.0);
                    add(f32::from(hi) / 255.0);
                }
            }
        }
    }
}

/// Stored texel format.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Texel {
    R32f,
    R16,
    R8,
    Rg8,
    Rgba8,
}

impl Texel {
    pub(super) fn bytes(self) -> usize {
        match self {
            Self::R8 => 1,
            Self::R16 | Self::Rg8 => 2,
            Self::R32f | Self::Rgba8 => 4,
        }
    }

    pub(super) fn vk_format(self, srgb: bool) -> u32 {
        match self {
            Self::R32f => vk::R32_SFLOAT,
            Self::R16 => vk::R16_UNORM,
            Self::R8 => vk::R8_UNORM,
            Self::Rg8 => vk::R8G8_UNORM,
            Self::Rgba8 if srgb => vk::R8G8B8A8_SRGB,
            Self::Rgba8 => vk::R8G8B8A8_UNORM,
        }
    }

    /// Linear float texels for the BCn encoders; sRGB color is decoded when `srgb`.
    pub(super) fn to_img(self, srgb: bool, size: u32, bytes: &[u8]) -> Img {
        let unorm8 = |b: u8| f32::from(b) / 255.0;
        let color = |b: u8| if srgb { srgb8_decode(b) } else { unorm8(b) };
        let px = bytes
            .chunks_exact(self.bytes())
            .map(|b| match self {
                Self::R32f => [f32::from_le_bytes([b[0], b[1], b[2], b[3]]), 0.0, 0.0, 1.0],
                Self::R16 => [
                    f32::from(u16::from_le_bytes([b[0], b[1]])) / 65535.0,
                    0.0,
                    0.0,
                    1.0,
                ],
                Self::R8 => [unorm8(b[0]), 0.0, 0.0, 1.0],
                Self::Rg8 => [unorm8(b[0]), unorm8(b[1]), 0.0, 1.0],
                Self::Rgba8 => [color(b[0]), color(b[1]), color(b[2]), unorm8(b[3])],
            })
            .collect();
        Img::of(size, size, px)
    }
}

/// How a coarser LOD texel comes from its $2 \times 2$ block of finer texels.
/// Arithmetic reductions write a NaN result as `0x7fc0_0000`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reduction {
    /// f32: `(a + b + c + d) * 0.25` with `a` top-left, `b` right of it, `c` below it, `d`
    /// diagonal. Integer channels: the mean of the finest texels under the texel, rounded
    /// once to the nearest value with ties to even; sRGB color is averaged in linear light.
    #[default]
    Mean,
    /// Per channel, with negative zero below positive zero and NaN losing to any number.
    Min,
    /// Per channel, with the same treatment of zeros and NaNs as [`Self::Min`].
    Max,
    /// The top-left texel.
    Nearest,
}

impl Reduction {
    pub(super) fn code(self) -> u8 {
        match self {
            Self::Mean => RasterLayer::MEAN,
            Self::Min => RasterLayer::MIN,
            Self::Max => RasterLayer::MAX,
            Self::Nearest => RasterLayer::NEAREST,
        }
    }
}

/// Builds the coarser levels of a raster from its finest rows as they arrive: level `k`
/// (1 for half the finest size) takes a row from every $2^k$ finest rows.
pub(super) struct Cascade {
    t: Texel,
    r: Reduction,
    /// Whether color channels are sRGB codes that average in fixed-point linear light.
    srgb_mean: bool,
    /// By level, from the first coarser one: the upper row of the pair being formed.
    pending: Vec<Option<Row>>,
}

/// A row of one level: stored texels, or the exact sums of the finest texel values under
/// each of its texels' channels.
enum Row {
    Texels(Vec<u8>),
    Sums(Vec<u64>),
    SrgbSums(Vec<u128>),
}

/// Bits below the point of the fixed-point linear light that sRGB means sum.
const LINEAR_BITS: u32 = 64;

impl Cascade {
    pub(super) fn new(t: Texel, r: Reduction, srgb: bool, coarser: usize) -> Self {
        Self {
            t,
            r,
            srgb_mean: srgb && r == Reduction::Mean && t == Texel::Rgba8,
            pending: Vec::from_fn(coarser, |_| None),
        }
    }

    /// Takes the next finest row; `emit(k, texels)` receives each row of level `k` it
    /// completes, finer levels first.
    pub(super) fn push(
        &mut self,
        finest: &[u8],
        mut emit: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let sums = self.t != Texel::R32f && self.r == Reduction::Mean;
        let mut row = if !sums {
            Row::Texels(finest.to_vec())
        } else if self.srgb_mean {
            Row::SrgbSums(
                finest
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|&[r, g, b, a]| {
                        [
                            srgb8_decode_fixed(r, LINEAR_BITS),
                            srgb8_decode_fixed(g, LINEAR_BITS),
                            srgb8_decode_fixed(b, LINEAR_BITS),
                            u128::from(a),
                        ]
                    })
                    .collect(),
            )
        } else if self.t == Texel::R16 {
            Row::Sums(
                finest
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| u64::from(u16::from_le_bytes(*b)))
                    .collect(),
            )
        } else {
            Row::Sums(finest.iter().map(|&b| u64::from(b)).collect())
        };
        for k in 0..self.pending.len() {
            let Some(top) = self.pending[k].take() else {
                self.pending[k] = Some(row);
                break;
            };
            row = match (top, row) {
                (Row::Texels(top), Row::Texels(bottom)) => {
                    let mut out = vec![0; bottom.len() / 2];
                    reduce_rows(self.t, self.r, &top, &bottom, &mut out);
                    emit(k + 1, &out)?;
                    Row::Texels(out)
                }
                (Row::Sums(top), Row::Sums(bottom)) => {
                    let mut out = vec![0; top.len() / 2];
                    let level = simd::level();
                    let channels = self.channels();
                    dispatch!(level, s => sum_unorm(s, channels, &top, &bottom, &mut out));
                    let shift = 2 * (k as u32 + 1);
                    let bytes = dispatch!(level, s => unorm_mean(s, self.t, &out, shift));
                    emit(k + 1, &bytes)?;
                    Row::Sums(out)
                }
                (Row::SrgbSums(top), Row::SrgbSums(bottom)) => {
                    let out = sum_srgb(&top, &bottom);
                    let shift = 2 * (k as u32 + 1);
                    let bytes: Vec<_> = out
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .flat_map(|&[r, g, b, a]| {
                            [
                                srgb8_encode_fixed(r, LINEAR_BITS + shift),
                                srgb8_encode_fixed(g, LINEAR_BITS + shift),
                                srgb8_encode_fixed(b, LINEAR_BITS + shift),
                                rounded_mean(a as u64, shift) as u8,
                            ]
                        })
                        .collect();
                    emit(k + 1, &bytes)?;
                    Row::SrgbSums(out)
                }
                _ => unreachable!("a cascade's rows are all texels or all sums"),
            };
        }
        Ok(())
    }

    fn channels(&self) -> usize {
        match self.t {
            Texel::R16 => 1,
            t => t.bytes(),
        }
    }
}

#[simd]
fn expand_rgb<S: Simd>(s: S, src: &[u8], dst: &mut [u8]) {
    let width = S::u8s::LEN;
    let step = width / 4 * 3;
    let mut indices = [0; 64];
    let mut alpha = [0; 64];
    for i in 0..width {
        indices[i] = (i / 4 * 3 + i % 4) as u8;
        if i % 4 == 3 {
            alpha[i] = 255;
        }
    }
    let indices = S::u8s::from_slice(s, &indices[..width]);
    let alpha = S::u8s::from_slice(s, &alpha[..width]);
    let groups = src.len().saturating_sub(width - step) / step;
    let (dst, tail) = dst.split_at_mut(groups * width);
    for (i, out) in dst.chunks_exact_mut(width).enumerate() {
        let v = S::u8s::from_slice(s, &src[i * step..][..width]);
        (v.swizzle_dyn(indices) | alpha).store_slice(out);
    }
    for (out, &rgb) in tail
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(src[groups * step..].as_chunks::<3>().0)
    {
        let [r, g, b] = rgb;
        *out = [r, g, b, 255];
    }
}

fn rounded_mean(s: u64, shift: u32) -> u64 {
    let (q, rest, half) = (s >> shift, s & ((1 << shift) - 1), 1 << (shift - 1));
    q + u64::from(rest > half || (rest == half && q & 1 == 1))
}

#[simd]
fn unorm_mean<S: Simd>(_: S, texel: Texel, sums: &[u64], shift: u32) -> Vec<u8> {
    if texel == Texel::R16 {
        sums.iter()
            .flat_map(|&v| (rounded_mean(v, shift) as u16).to_le_bytes())
            .collect()
    } else {
        sums.iter().map(|&v| rounded_mean(v, shift) as u8).collect()
    }
}

// A raster has at most 23 coarser levels, so even a full 16-bit channel sum fits in 62 bits.
#[simd]
fn sum_unorm<S: Simd>(_: S, channels: usize, top: &[u64], bottom: &[u64], out: &mut [u64]) {
    match channels {
        1 => sum_pairs::<1>(top, bottom, out),
        2 => sum_pairs::<2>(top, bottom, out),
        4 => sum_pairs::<4>(top, bottom, out),
        _ => unreachable!("stored channel count"),
    }
}

#[inline(always)]
fn sum_pairs<const C: usize>(top: &[u64], bottom: &[u64], out: &mut [u64]) {
    let top = top.as_chunks::<C>().0.as_chunks::<2>().0;
    let bottom = bottom.as_chunks::<C>().0.as_chunks::<2>().0;
    for ((&[a, b], &[c, d]), out) in top.iter().zip(bottom).zip(out.as_chunks_mut::<C>().0) {
        *out = std::array::from_fn(|i| a[i] + b[i] + c[i] + d[i]);
    }
}

fn sum_srgb(top: &[u128], bottom: &[u128]) -> Vec<u128> {
    let top = top.as_chunks::<8>().0;
    let bottom = bottom.as_chunks::<8>().0;
    top.iter()
        .zip(bottom)
        .flat_map(|(t, b)| std::array::from_fn::<_, 4, _>(|c| t[c] + t[c + 4] + b[c] + b[c + 4]))
        .collect()
}

fn reduce_rows(t: Texel, r: Reduction, top: &[u8], bottom: &[u8], out: &mut [u8]) {
    let level = simd::level();
    if t == Texel::R32f && r != Reduction::Nearest {
        dispatch!(level, s => reduce_float(s, r, top, bottom, out));
    } else if t == Texel::R16 && r != Reduction::Nearest {
        dispatch!(level, s => reduce_unorm16(s, r, top, bottom, out));
    } else {
        let bytes = t.bytes();
        dispatch!(level, s => reduce_bytes(s, r, bytes, top, bottom, out));
    }
}

#[simd]
fn reduce_float<S: Simd>(_: S, r: Reduction, top: &[u8], bottom: &[u8], out: &mut [u8]) {
    for ((&[a, b], &[c, d]), out) in top
        .as_chunks::<4>()
        .0
        .as_chunks::<2>()
        .0
        .iter()
        .zip(bottom.as_chunks::<4>().0.as_chunks::<2>().0)
        .zip(out.as_chunks_mut::<4>().0)
    {
        let [a, b, c, d] = [a, b, c, d].map(f32::from_le_bytes);
        let v = match r {
            Reduction::Mean => (a + b + c + d) * 0.25,
            Reduction::Min => a.min(b).min(c).min(d),
            Reduction::Max => a.max(b).max(c).max(d),
            Reduction::Nearest => unreachable!("nearest copies the top-left texel"),
        };
        let bits = if v.is_nan() {
            0x7fc0_0000
        } else if v == 0.0 {
            // The floating-point min and max can return either sign when zeros tie.
            let inputs = [a, b, c, d].map(f32::to_bits);
            match r {
                Reduction::Min if inputs.contains(&(-0.0f32).to_bits()) => (-0.0f32).to_bits(),
                Reduction::Max if inputs.contains(&0.0f32.to_bits()) => 0.0f32.to_bits(),
                _ => v.to_bits(),
            }
        } else {
            v.to_bits()
        };
        *out = bits.to_le_bytes();
    }
}

#[inline(always)]
fn split_pixels<S: Simd>(bytes: usize, a: S::u8s, b: S::u8s) -> (S::u8s, S::u8s) {
    match bytes {
        1 => a.deinterleave(b),
        2 => {
            let (l, r) = S::u16s::from_bytes(a).deinterleave(S::u16s::from_bytes(b));
            (l.to_bytes(), r.to_bytes())
        }
        4 => {
            let (l, r) = S::u32s::from_bytes(a).deinterleave(S::u32s::from_bytes(b));
            (l.to_bytes(), r.to_bytes())
        }
        _ => unreachable!("stored texel size"),
    }
}

#[simd]
fn reduce_bytes<S: Simd>(
    s: S,
    r: Reduction,
    bytes: usize,
    top: &[u8],
    bottom: &[u8],
    out: &mut [u8],
) {
    let width = S::u8s::LEN;
    let mut chunks = out.chunks_exact_mut(width);
    let load = |row: &[u8], at: usize| {
        let a = S::u8s::from_slice(s, &row[at..][..width]);
        let b = S::u8s::from_slice(s, &row[at + width..][..width]);
        split_pixels::<S>(bytes, a, b)
    };
    for (i, dst) in chunks.by_ref().enumerate() {
        let at = 2 * i * width;
        let (a, b) = load(top, at);
        let merged = match r {
            Reduction::Nearest => a,
            Reduction::Min => {
                let (c, d) = load(bottom, at);
                a.min(b).min(c).min(d)
            }
            Reduction::Max => {
                let (c, d) = load(bottom, at);
                a.max(b).max(c).max(d)
            }
            Reduction::Mean => unreachable!("integer means reduce from sums"),
        };
        merged.store_slice(dst);
    }
    let tail = chunks.into_remainder();
    let start = top.len() - 2 * tail.len();
    for (i, v) in tail.iter_mut().enumerate() {
        let at = start + 2 * (i / bytes) * bytes + i % bytes;
        *v = match r {
            Reduction::Nearest => top[at],
            Reduction::Min => top[at]
                .min(top[at + bytes])
                .min(bottom[at])
                .min(bottom[at + bytes]),
            Reduction::Max => top[at]
                .max(top[at + bytes])
                .max(bottom[at])
                .max(bottom[at + bytes]),
            Reduction::Mean => unreachable!("integer means reduce from sums"),
        };
    }
}

#[simd]
fn reduce_unorm16<S: Simd>(s: S, r: Reduction, top: &[u8], bottom: &[u8], out: &mut [u8]) {
    let width = S::u8s::LEN;
    let mut chunks = out.chunks_exact_mut(width);
    let load = |row: &[u8], at: usize| {
        let a = S::u16s::from_bytes(S::u8s::from_slice(s, &row[at..][..width]));
        let b = S::u16s::from_bytes(S::u8s::from_slice(s, &row[at + width..][..width]));
        a.deinterleave(b)
    };
    for (i, dst) in chunks.by_ref().enumerate() {
        let at = 2 * i * width;
        let (a, b) = load(top, at);
        let (c, d) = load(bottom, at);
        let merged = match r {
            Reduction::Min => a.min(b).min(c).min(d),
            Reduction::Max => a.max(b).max(c).max(d),
            _ => unreachable!("only minimum and maximum reduce UNORM16"),
        };
        merged.to_bytes().store_slice(dst);
    }
    let tail = chunks.into_remainder();
    let start = top.len() - 2 * tail.len();
    let top = top[start..].as_chunks::<2>().0.as_chunks::<2>().0;
    let bottom = bottom[start..].as_chunks::<2>().0.as_chunks::<2>().0;
    for ((&[a, b], &[c, d]), o) in top.iter().zip(bottom).zip(tail.as_chunks_mut::<2>().0) {
        let [a, b, c, d] = [a, b, c, d].map(u16::from_le_bytes);
        let v = match r {
            Reduction::Min => a.min(b).min(c).min(d),
            Reduction::Max => a.max(b).max(c).max(d),
            _ => unreachable!("only minimum and maximum reduce UNORM16"),
        };
        *o = v.to_le_bytes();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The coarser levels of the square `finest` (`size` texels a side) through the cascade,
    /// from level 1.
    fn cascade(t: Texel, srgb: bool, size: usize, coarser: usize, finest: &[u8]) -> Vec<Vec<u8>> {
        let mut c = Cascade::new(t, Reduction::Mean, srgb, coarser);
        let mut levels = vec![Vec::new(); coarser];
        for row in finest.chunks_exact(finest.len() / size) {
            c.push(row, |k, out| {
                levels[k - 1].extend_from_slice(out);
                Ok(())
            })
            .unwrap();
        }
        levels
    }

    /// The finest values of channel `ch` under texel `(x, y)` of level `k`.
    fn block(
        finest: &[u32],
        size: usize,
        channels: usize,
        k: usize,
        x: usize,
        y: usize,
        ch: usize,
    ) -> impl Iterator<Item = u32> + '_ {
        let n = 1 << k;
        (0..n * n).map(move |i| finest[((y * n + i / n) * size + x * n + i % n) * channels + ch])
    }

    fn noise(len: usize, mut s: u64) -> impl Iterator<Item = u64> {
        (0..len).map(move |_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        })
    }

    #[test]
    fn integer_means_are_the_rounded_means_of_the_finest_texels() {
        let (size, coarser) = (512, 9);
        let finest: Vec<u32> = noise(size * size, 0x9E37_79B9_7F4A_7C15)
            .map(|v| (v >> 48) as u32)
            .collect();
        let bytes: Vec<u8> = finest
            .iter()
            .flat_map(|&v| (v as u16).to_le_bytes())
            .collect();
        let levels = cascade(Texel::R16, false, size, coarser, &bytes);
        for (k, level) in (1..).zip(&levels) {
            let m = size >> k;
            for (i, got) in level.as_chunks::<2>().0.iter().enumerate() {
                let n = 1u64 << (2 * k);
                let sum: u64 = block(&finest, size, 1, k, i % m, i / m, 0)
                    .map(u64::from)
                    .sum();
                let (q, r) = (sum / n, sum % n);
                let want = q + u64::from(2 * r > n || (2 * r == n && q % 2 == 1));
                assert_eq!(
                    u64::from(u16::from_le_bytes(*got)),
                    want,
                    "level {k} texel {i}"
                );
            }
        }
    }

    #[test]
    fn srgb_means_average_the_finest_texels_in_linear_light() {
        let (size, coarser) = (128, 7);
        let finest: Vec<u32> = noise(size * size * 4, 0x2545_F491_4F6C_DD1D)
            .map(|v| (v >> 56) as u32)
            .collect();
        let bytes: Vec<u8> = finest.iter().map(|&v| v as u8).collect();
        let levels = cascade(Texel::Rgba8, true, size, coarser, &bytes);
        for (k, level) in (1..).zip(&levels) {
            let m = size >> k;
            for (i, &got) in level.iter().enumerate() {
                let (px, ch) = (i / 4, i % 4);
                let values = block(&finest, size, 4, k, px % m, px / m, ch);
                let n = (1u64 << (2 * k)) as f64;
                let want = if ch < 3 {
                    let linear: f64 = values
                        .map(|v| orr_color::srgb_decode(f64::from(v) / 255.0))
                        .sum();
                    (orr_color::srgb_encode(linear / n) * 255.0).round_ties_even()
                } else {
                    (values.map(f64::from).sum::<f64>() / n).round_ties_even()
                };
                assert_eq!(f64::from(got), want, "level {k} texel {px} channel {ch}");
            }
        }
    }
}
