use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch};

use crate::{BcLayout, Codec, DEFAULT_CHUNK, Error, Filter, Result};

impl Codec {
    pub(crate) fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::Zstd),
            2 => Some(Self::GDeflate),
            _ => None,
        }
    }
}

impl Filter {
    /// The filter's nibble in [`crate::Blob::codec`].
    pub(crate) fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::BytePlanes4 => 1,
            Self::BcSplit(l) => 2 + l as u8,
            Self::BytePlanes16 => 9,
        }
    }

    pub(crate) fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::BytePlanes4),
            9 => Some(Self::BytePlanes16),
            c => BcLayout::ALL
                .get(usize::from(c) - 2)
                .map(|&l| Self::BcSplit(l)),
        }
    }

    /// Writes the filtered form of `src` to `dst`.
    pub(crate) fn apply(self, level: Level, src: &[u8], dst: &mut Vec<u8>) {
        match self {
            Self::None => {
                dst.clear();
                dst.extend_from_slice(src);
            }
            Self::BytePlanes4 => split_planes(level, src, dst),
            Self::BcSplit(l) => l.split(level, src, dst),
            Self::BytePlanes16 => split_planes16(src, dst),
        }
    }

    /// Largest filtered form of `raw` bytes.
    fn max_len(self, raw: usize) -> usize {
        match self {
            Self::BcSplit(l) => l.max_split_len(raw),
            _ => raw,
        }
    }

    fn undo(self, src: &[u8], dst: &mut [u8]) -> Result<()> {
        if let Self::BcSplit(l) = self {
            return l.join(src, dst);
        }
        check_len(src.len(), dst.len())?;
        match self {
            Self::BytePlanes4 => join_planes(src, dst),
            Self::BytePlanes16 => join_planes16(src, dst),
            _ => dst.copy_from_slice(src),
        }
        Ok(())
    }
}

fn split_planes(level: Level, src: &[u8], dst: &mut Vec<u8>) {
    let n = src.len() / 4;
    dst.resize(src.len(), 0);
    let (pixels, tail) = src.split_at(n * 4);
    let (planes, out_tail) = dst.split_at_mut(n * 4);
    let (rg, ba) = planes.split_at_mut(n * 2);
    let (r, g) = rg.split_at_mut(n);
    let (b, a) = ba.split_at_mut(n);
    dispatch!(level, s => split(s, pixels, [r, g, b, a]));
    out_tail.copy_from_slice(tail);
}

/// Byte `i` of every whole 16-byte block of `src` into plane `i` of `dst`; the bytes after the
/// last whole block at the end.
fn split_planes16(src: &[u8], dst: &mut Vec<u8>) {
    let (blocks, tail) = src.as_chunks::<16>();
    let n = blocks.len();
    dst.resize(src.len(), 0);
    for (i, plane) in dst[..16 * n].chunks_exact_mut(n.max(1)).enumerate() {
        for (out, block) in plane.iter_mut().zip(blocks) {
            *out = block[i];
        }
    }
    dst[16 * n..].copy_from_slice(tail);
}

/// Undoes [`split_planes16`] into `dst`, of `src`'s length.
fn join_planes16(src: &[u8], dst: &mut [u8]) {
    let (blocks, tail) = dst.as_chunks_mut::<16>();
    let n = blocks.len();
    for (i, plane) in src[..16 * n].chunks_exact(n.max(1)).enumerate() {
        for (block, &b) in blocks.iter_mut().zip(plane) {
            block[i] = b;
        }
    }
    tail.copy_from_slice(&src[16 * n..]);
}

fn join_planes(src: &[u8], dst: &mut [u8]) {
    let n = src.len() / 4;
    let (out, out_tail) = dst.split_at_mut(n * 4);
    let planes = std::array::from_fn(|i| &src[i * n..][..n]);
    dispatch!(Level::new(), s => join(s, planes, out));
    out_tail.copy_from_slice(&src[n * 4..]);
}

#[inline(always)]
fn split<S: Simd>(s: S, src: &[u8], mut planes: [&mut [u8]; 4]) {
    let width = S::u8s::LEN;
    let mut groups = src.chunks_exact(4 * width);
    for (i, pixels) in groups.by_ref().enumerate() {
        let [a, b, c, d] =
            std::array::from_fn(|p| S::u8s::from_slice(s, &pixels[p * width..][..width]));
        let (rb0, ga0) = a.deinterleave(b);
        let (rb1, ga1) = c.deinterleave(d);
        let (r, b) = rb0.deinterleave(rb1);
        let (g, a) = ga0.deinterleave(ga1);
        for (plane, vector) in planes.iter_mut().zip([r, g, b, a]) {
            vector.store_slice(&mut plane[i * width..][..width]);
        }
    }
    let tail = groups.remainder().as_chunks::<4>().0;
    let start = planes[0].len() - tail.len();
    for (i, pixel) in tail.iter().enumerate() {
        for (plane, &channel) in planes.iter_mut().zip(pixel) {
            plane[start + i] = channel;
        }
    }
}

#[inline(always)]
fn join<S: Simd>(s: S, planes: [&[u8]; 4], dst: &mut [u8]) {
    let width = S::u8s::LEN;
    let mut groups = dst.chunks_exact_mut(4 * width);
    for (i, out) in groups.by_ref().enumerate() {
        let [r, g, b, a] = planes.map(|p| S::u8s::from_slice(s, &p[i * width..][..width]));
        let (rb0, rb1) = r.interleave(b);
        let (ga0, ga1) = g.interleave(a);
        let (a, b) = rb0.interleave(ga0);
        let (c, d) = rb1.interleave(ga1);
        for (part, vector) in out.chunks_exact_mut(width).zip([a, b, c, d]) {
            vector.store_slice(part);
        }
    }
    let tail = groups.into_remainder().as_chunks_mut::<4>().0;
    let start = planes[0].len() - tail.len();
    for (i, out) in tail.iter_mut().enumerate() {
        *out = planes.map(|p| p[start + i]);
    }
}

/// Decodes one stored chunk into `dst`, whose length is the chunk's decoded length.
pub(crate) fn decode_chunk(codec: Codec, filter: Filter, src: &[u8], dst: &mut [u8]) -> Result<()> {
    match (codec, filter) {
        (Codec::None, _) => filter.undo(src, dst),
        (_, Filter::None) => {
            let n = decompress(codec, src, dst)?;
            check_len(n, dst.len())
        }
        _ => {
            let len = filter.max_len(dst.len());
            let own = dst.len() > DEFAULT_CHUNK as usize;
            let mut undo = move |scratch: &mut [u8]| {
                let n = decompress(codec, src, scratch)?;
                filter.undo(&scratch[..n], dst)
            };
            if own {
                return undo(&mut vec![0; len]);
            }
            FILTERED.with_borrow_mut(|scratch| {
                if scratch.len() < len {
                    scratch.resize(len, 0);
                }
                undo(&mut scratch[..len])
            })
        }
    }
}

thread_local! {
    /// A filtered chunk of up to the default chunk length between its decompression and the
    /// filter's undo, kept between chunks so that each decode neither allocates nor clears
    /// it. Longer ones, such as whole mount blobs, take memory of their own.
    static FILTERED: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn check_len(n: usize, want: usize) -> Result<()> {
    if n == want {
        Ok(())
    } else {
        Err(Error::Decode(format!("{n} decoded bytes for {want}")))
    }
}

/// Decompresses `src` into the front of `dst` and returns the decoded length.
fn decompress(codec: Codec, src: &[u8], dst: &mut [u8]) -> Result<usize> {
    match codec {
        Codec::None => unreachable!("stored chunks are not decompressed"),
        Codec::Zstd => {
            zstd::bulk::decompress_to_buffer(src, dst).map_err(|e| Error::Decode(e.to_string()))
        }
        Codec::GDeflate => {
            crate::gdeflate::decompress(src, dst)?;
            Ok(dst.len())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every filter the GPU undoes puts each byte where its field table says, and the CPU undoes
    /// it; the others have no table.
    #[test]
    fn gpu_field_tables_place_every_byte_where_the_filter_does() {
        let mut filters = vec![Filter::None, Filter::BytePlanes4, Filter::BytePlanes16];
        filters.extend(BcLayout::ALL.map(Filter::BcSplit));
        for filter in filters {
            let Some((log2, table)) = filter.gpu_fields() else {
                assert!(matches!(
                    filter,
                    Filter::None | Filter::BcSplit(BcLayout::Bc4 | BcLayout::Bc6h | BcLayout::Bc7)
                ));
                continue;
            };
            assert_eq!(filter.for_gdeflate(), filter);
            let block = 1 << log2;
            let src: Vec<u8> = (0..1000 * block + 5)
                .map(|i| ((i * 7) ^ (i >> 9)) as u8)
                .collect();
            let mut filtered = Vec::new();
            filter.apply(Level::new(), &src, &mut filtered);
            let n = src.len() / block;
            for (o, &byte) in src.iter().enumerate() {
                let at = if o < n * block {
                    let f = table[o % block] as usize;
                    (f & 0xff) * n + o / block * ((f >> 8) & 0xff) + (f >> 16)
                } else {
                    o
                };
                assert_eq!(filtered[at], byte, "{filter:?} byte {o}");
            }
            let mut back = vec![0; src.len()];
            filter.undo(&filtered, &mut back).unwrap();
            assert_eq!(back, src, "{filter:?}");
        }
        let gdeflate = |l| Filter::BcSplit(l).for_gdeflate();
        assert_eq!(gdeflate(BcLayout::Bc7), Filter::BytePlanes16);
        assert_eq!(gdeflate(BcLayout::Bc6h), Filter::BytePlanes16);
        assert_eq!(gdeflate(BcLayout::Bc4), Filter::None);
    }

    #[test]
    fn fixed_filters_match_the_stored_field_order() {
        let level = Level::new();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let levels = [
            Some(level),
            level.as_sse2().map(Simd::level),
            level.as_sse4_2().map(Simd::level),
            level.as_avx2().map(Simd::level),
            level.as_avx512().map(Simd::level),
        ];
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let levels = [Some(level)];

        use BcLayout::{Bc1, Bc2, Bc3, Bc4, Bc5};
        let cases: [(Filter, &[(usize, usize)]); 6] = [
            (Filter::BytePlanes4, &[(0, 1), (1, 1), (2, 1), (3, 1)]),
            (Filter::BcSplit(Bc1), &[(0, 4), (4, 4)]),
            (Filter::BcSplit(Bc2), &[(8, 4), (0, 8), (12, 4)]),
            (Filter::BcSplit(Bc3), &[(0, 2), (8, 4), (2, 6), (12, 4)]),
            (Filter::BcSplit(Bc4), &[(0, 2), (2, 6)]),
            (Filter::BcSplit(Bc5), &[(0, 2), (8, 2), (2, 6), (10, 6)]),
        ];
        for (filter, fields) in cases {
            let block: usize = fields.iter().map(|&(_, len)| len).sum();
            let end = 259 * block;
            let src: Vec<_> = (0..end + 3).map(|i| (i ^ (i >> 8)) as u8).collect();
            let mut expected = Vec::new();
            for &(offset, len) in fields {
                for bytes in src[..end].chunks_exact(block) {
                    expected.extend_from_slice(&bytes[offset..offset + len]);
                }
            }
            expected.extend_from_slice(&src[end..]);
            for level in levels.into_iter().flatten() {
                let mut split = Vec::new();
                filter.apply(level, &src, &mut split);
                assert_eq!(split, expected, "{filter:?} at {level:?}");
            }
        }
    }
}
