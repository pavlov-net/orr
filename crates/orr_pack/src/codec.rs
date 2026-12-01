use crate::{BcLayout, Codec, DEFAULT_CHUNK, Error, Filter, GDeflate, Result};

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
        }
    }

    pub(crate) fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::BytePlanes4),
            c => BcLayout::ALL
                .get(usize::from(c) - 2)
                .map(|&l| Self::BcSplit(l)),
        }
    }

    /// Writes the filtered form of `src` to `dst`.
    pub(crate) fn apply(self, src: &[u8], dst: &mut Vec<u8>) {
        match self {
            Self::None => {
                dst.clear();
                dst.extend_from_slice(src);
            }
            Self::BytePlanes4 => split_planes(src, dst),
            Self::BcSplit(l) => l.split(src, dst),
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
            _ => dst.copy_from_slice(src),
        }
        Ok(())
    }
}

fn split_planes(src: &[u8], dst: &mut Vec<u8>) {
    let n = src.len() / 4;
    dst.resize(src.len(), 0);
    let (pixels, tail) = src.split_at(n * 4);
    let (planes, out_tail) = dst.split_at_mut(n * 4);
    let (rg, ba) = planes.split_at_mut(n * 2);
    let (r, g) = rg.split_at_mut(n);
    let (b, a) = ba.split_at_mut(n);
    dispatch!(Level::new(), s => split(s, pixels, [r, g, b, a]));
    out_tail.copy_from_slice(tail);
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
/// GDeflate chunks need `gdeflate`.
pub(crate) fn decode_chunk(
    codec: Codec,
    filter: Filter,
    gdeflate: Option<&dyn GDeflate>,
    src: &[u8],
    dst: &mut [u8],
) -> Result<()> {
    match (codec, filter) {
        (Codec::None, _) => filter.undo(src, dst),
        (_, Filter::None) => {
            let n = decompress(codec, gdeflate, src, dst)?;
            check_len(n, dst.len())
        }
        _ => {
            let len = filter.max_len(dst.len());
            let own = dst.len() > DEFAULT_CHUNK as usize;
            let mut undo = move |scratch: &mut [u8]| {
                let n = decompress(codec, gdeflate, src, scratch)?;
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
fn decompress(
    codec: Codec,
    gdeflate: Option<&dyn GDeflate>,
    src: &[u8],
    dst: &mut [u8],
) -> Result<usize> {
    match codec {
        Codec::None => unreachable!("stored chunks are not decompressed"),
        Codec::Zstd => {
            zstd::bulk::decompress_to_buffer(src, dst).map_err(|e| Error::Decode(e.to_string()))
        }
        Codec::GDeflate => {
            gdeflate.ok_or(Error::GDeflate)?.decompress(src, dst)?;
            Ok(dst.len())
        }
    }
}
use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch};
