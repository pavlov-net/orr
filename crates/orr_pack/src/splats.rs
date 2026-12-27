//! Splats class: a field of 3D Gaussian splats, each a Gaussian that emits the light it was
//! captured with.
//!
//! Blob 0 holds the [`SplatsHeader`]. A blob per page of [`PAGE`] splats follows with their
//! [`SplatGpu`] records, and then, of a field whose harmonics go past degree 0, a blob per page with
//! those, both as the GPU reads them (`orr_pack.splats`).

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use half::f16;
use orr_math::{Mat3, Quat, Vec3};

use crate::blob::read;
use crate::{Aabb, Error, Result};

/// The splats class's format version, the [`Entry::schema`](crate::Entry::schema) of its entries.
pub const SCHEMA: u16 = 1;

/// The splats of a page, the last of which holds what is left.
pub const PAGE: u32 = 1 << 16;

/// The opacity below which a splat ends, unorm16 as [`SplatGpu::opacity`] is. NVIDIA's
/// `vk_gaussian_splatting` ends them at 0.0113. `KHR_gaussian_splatting` assumes 3 standard deviations
/// instead, which draws captures 1.5 to 2.3 times slower for a small change of the image.
pub const CUTOFF: u16 = 741;

/// The highest degree of spherical harmonics a field holds.
pub const MAX_DEGREE: u32 = 3;

/// The thinnest a splat may be, of its largest standard deviation: below that its shape is lost to
/// the rounding of its rotation.
const THINNEST: f32 = 1e-6;

/// The coefficients per channel of the degrees from 1 to `degree`.
pub const fn harmonics(degree: u32) -> usize {
    ((degree + 1) * (degree + 1) - 1) as usize
}

/// The words a splat's coefficients of the degrees from 1 to `degree` take: a byte for the power of
/// two they share, then a snorm8 per channel and coefficient.
pub const fn harmonic_words(degree: u32) -> u32 {
    match degree {
        0 => 0,
        _ => (1 + 3 * harmonics(degree) as u32).div_ceil(4),
    }
}

/// Blob 0.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct SplatsHeader {
    /// Splats of the field.
    pub count: u32,
    /// The degree of its spherical harmonics, at most [`MAX_DEGREE`].
    pub degree: u32,
    /// 1: its colors are linear Rec.709, else sRGB.
    pub linear: u32,
    /// The box of its splats' [`SplatGpu::bounds`]; [`Aabb::EMPTY`] without any.
    pub bounds: Aabb,
}

impl SplatsHeader {
    /// Reads blob 0.
    pub fn parse(blob: &[u8]) -> Result<Self> {
        let h: Self = read(blob, 0).ok_or(Error::Malformed("splats header"))?;
        if h.degree > MAX_DEGREE || h.linear > 1 {
            return Err(Error::Malformed("splats header"));
        }
        Ok(h)
    }

    /// Pages of the field.
    pub fn pages(&self) -> usize {
        self.count.div_ceil(PAGE) as usize
    }

    /// The splats of page `p`.
    pub fn page(&self, p: usize) -> Range<usize> {
        let first = p * PAGE as usize;
        first..(first + PAGE as usize).min(self.count as usize)
    }

    /// The blob of page `p`'s records.
    pub fn records_blob(&self, p: usize) -> usize {
        1 + p
    }

    /// The blob of page `p`'s harmonics; none in a field without them.
    pub fn harmonics_blob(&self, p: usize) -> Option<usize> {
        (self.degree > 0).then(|| 1 + self.pages() + p)
    }

    /// The words of a splat's harmonics.
    pub fn harmonic_words(&self) -> usize {
        harmonic_words(self.degree) as usize
    }
}

/// One splat: a 3D Gaussian of light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Splat {
    /// Its center, in the field's space.
    pub position: [f32; 3],
    /// The quaternion (x, y, z, w) that turns its axes into the field's.
    pub rotation: [f32; 4],
    /// Its standard deviations along its axes, not their logarithms.
    pub scale: [f32; 3],
    /// Its opacity at the center, 0 to 1, not its logit.
    pub opacity: f32,
    /// Its color, to which its harmonics add. Captures that store a degree-0 coefficient $c$ mean
    /// $0.5 + 0.28209479 c$.
    pub color: [f32; 3],
}

/// One splat as rays read it, in the field's space.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct SplatGpu {
    /// Its center.
    pub position: [f32; 3],
    /// The unit quaternion (x, y, z, w) of its axes, 4x snorm16.
    pub rotation: [u32; 2],
    /// Its standard deviations along them.
    pub scale: [f32; 3],
    /// Its color before the harmonics, 3x f16, and its opacity at the center, unorm16.
    pub color: [u32; 2],
}

impl SplatGpu {
    /// `splat` packed; none where no ray can meet it: with an opacity of at most [`CUTOFF`], a size of
    /// 0, or a number that is not finite.
    fn pack(splat: &Splat) -> Option<Self> {
        let rotation = Quat::from_array(splat.rotation);
        let scale = Vec3::from_array(splat.scale).abs();
        let size = scale.max_element();
        let color = splat.color.map(f16::from_f32);
        let finite = Vec3::from_array(splat.position).is_finite()
            && color.iter().all(|c| c.is_finite())
            && rotation.is_finite()
            && scale.is_finite();
        let opacity = (splat.opacity.clamp(0.0, 1.0) * 65535.0).round() as u16;
        if !(finite && size > 0.0 && rotation.length_squared() > 0.0 && opacity > CUTOFF) {
            return None;
        }
        let turn = rotation
            .normalize()
            .to_array()
            .map(|c| u32::from((c * 32767.0).round() as i16 as u16));
        let [r, g, b] = color.map(|c| u32::from(c.to_bits()));
        Some(Self {
            position: splat.position,
            rotation: [turn[0] | turn[1] << 16, turn[2] | turn[3] << 16],
            scale: scale.max(Vec3::splat(size * THINNEST)).to_array(),
            color: [r | g << 16, b | u32::from(opacity) << 16],
        })
    }

    /// The rotation that turns its axes into the field's.
    pub fn axes(&self) -> Quat {
        let [a, b] = self.rotation;
        let [x, y, z, w] = [a, a >> 16, b, b >> 16].map(|c| f32::from(c as u16 as i16));
        Quat::from_xyzw(x, y, z, w).normalize()
    }

    /// Its opacity at the center, unorm16.
    pub fn opacity(&self) -> u16 {
        (self.color[1] >> 16) as u16
    }

    /// The box around it where its opacity is above [`CUTOFF`].
    pub fn bounds(&self) -> Aabb {
        let over = f32::from(self.opacity()) / f32::from(CUTOFF);
        // Wider than the rounding of a shader's opacity at the cutoff.
        let reach = (2.0 * over.ln()).sqrt() + 1e-3;
        let axes = Mat3::from_quat(self.axes());
        let half = Mat3::from_diagonal(Vec3::from_array(self.scale) * reach);
        let half = half.mul_mat3(&axes.transpose());
        let half = Vec3::new(
            half.x_axis.length(),
            half.y_axis.length(),
            half.z_axis.length(),
        );
        let center = Vec3::from_array(self.position);
        Aabb {
            min: (center - half).to_array().map(f32::next_down),
            max: (center + half).to_array().map(f32::next_up),
        }
    }
}

/// A field of splats, built one by one.
#[derive(Clone, Debug, PartialEq)]
pub struct Splats {
    header: SplatsHeader,
    records: Vec<SplatGpu>,
    harmonics: Vec<u32>,
}

impl Splats {
    /// A field without splats whose spherical harmonics go up to `degree`. Its colors are linear
    /// Rec.709 where `linear`, else sRGB, as captures from photographs are. Panics with a degree above
    /// [`MAX_DEGREE`].
    pub fn new(degree: u32, linear: bool) -> Self {
        assert!(degree <= MAX_DEGREE, "harmonics of degree {degree}");
        Self {
            header: SplatsHeader {
                count: 0,
                degree,
                linear: linear.into(),
                bounds: Aabb::EMPTY,
            },
            records: Vec::new(),
            harmonics: Vec::new(),
        }
    }

    /// Adds `splat` with the [`harmonics`](fn@harmonics) coefficients of its real spherical harmonics
    /// from degree 1 on, by degree and then by order from the lowest. The basis, its signs and its
    /// direction, from the eye to the splat in the field's space, are those of the reference
    /// implementation of 3D Gaussian splatting, which glTF's `KHR_gaussian_splatting` takes.
    ///
    /// A splat that no ray can meet is dropped: one with an opacity of at most 0.0113, a size of 0, or
    /// a number that is not finite. Panics with another number of coefficients.
    pub fn push(&mut self, splat: &Splat, coefficients: &[[f32; 3]]) {
        let degree = self.header.degree;
        let n = harmonics(degree);
        assert_eq!(coefficients.len(), n, "harmonics of degree {degree}");
        if !coefficients.iter().flatten().all(|c| c.is_finite()) {
            return;
        }
        if let Some(packed) = SplatGpu::pack(splat) {
            self.header.count += 1;
            self.header.bounds.union(&packed.bounds());
            self.records.push(packed);
            self.push_harmonics(coefficients);
        }
    }

    /// Adds the splats of each of `parts`, fields of the same degree and color space.
    pub fn append(&mut self, parts: &[Self]) {
        let count = parts.iter().map(|p| p.records.len()).sum();
        self.records.reserve_exact(count);
        self.harmonics
            .reserve_exact(count * self.header.harmonic_words());
        for p in parts {
            let kind = |h: &SplatsHeader| (h.degree, h.linear);
            assert_eq!(kind(&p.header), kind(&self.header), "one kind of field");
            self.header.count += p.header.count;
            self.header.bounds.union(&p.header.bounds);
            self.records.extend_from_slice(&p.records);
            self.harmonics.extend_from_slice(&p.harmonics);
        }
    }

    fn push_harmonics(&mut self, coefficients: &[[f32; 3]]) {
        const BYTES: usize = 4 * harmonic_words(MAX_DEGREE) as usize;
        let largest = coefficients
            .iter()
            .flatten()
            .fold(0.0f32, |m, c| m.max(c.abs()));
        // The power of two at or above the largest.
        let exponent = (largest.log2().ceil() as i32).clamp(-126, 127);
        let step = 2f32.powi(exponent) / 127.0;
        let mut bytes = [0u8; BYTES];
        bytes[0] = (exponent + 128) as u8;
        for (to, c) in bytes[1..].iter_mut().zip(coefficients.iter().flatten()) {
            *to = (c / step).round().clamp(-127.0, 127.0) as i8 as u8;
        }
        let words = &bytes[..4 * self.header.harmonic_words()];
        let words = words.as_chunks().0.iter().map(|&w| u32::from_le_bytes(w));
        self.harmonics.extend(words);
    }

    /// Blob 0.
    pub fn header(&self) -> SplatsHeader {
        self.header
    }

    /// Page `p`'s records and harmonics.
    pub fn page(&self, p: usize) -> (&[SplatGpu], &[u32]) {
        let (page, words) = (self.header.page(p), self.header.harmonic_words());
        let harmonics = words * page.start..words * page.end;
        (&self.records[page], &self.harmonics[harmonics])
    }

    /// The splats kept, in the order they came in.
    pub fn records(&self) -> &[SplatGpu] {
        &self.records
    }

    /// The [`harmonic_words`] of each of them.
    pub fn harmonics(&self) -> &[u32] {
        &self.harmonics
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPLAT: Splat = Splat {
        position: [1.0, -2.0, 3.5],
        rotation: [0.0, 0.0, 2.0, 0.0],
        scale: [0.5, 0.0, 2.0],
        opacity: 0.5,
        color: [0.25, 1.5, -0.5],
    };

    const HEADER: SplatsHeader = SplatsHeader {
        count: 0,
        degree: 0,
        linear: 0,
        bounds: Aabb::EMPTY,
    };

    #[test]
    fn packs_what_rays_can_meet() {
        let mut field = Splats::new(1, true);
        let harmonics = [[0.5, -1.0, 0.0], [0.25, 0.0, 0.0], [0.0, 0.0, 1.0]];
        field.push(&SPLAT, &harmonics);
        let faint = f32::from(CUTOFF) / 65535.0;
        for unseen in [
            Splat {
                opacity: faint,
                ..SPLAT
            },
            Splat {
                scale: [0.0; 3],
                ..SPLAT
            },
            Splat {
                rotation: [0.0; 4],
                ..SPLAT
            },
            Splat {
                position: [f32::NAN, 0.0, 0.0],
                ..SPLAT
            },
            // Past what the color's half floats hold.
            Splat {
                color: [1e6, 0.0, 0.0],
                ..SPLAT
            },
        ] {
            field.push(&unseen, &harmonics);
        }
        field.push(&SPLAT, &[[f32::INFINITY; 3]; 3]);
        let header = field.header();
        assert_eq!((header.count, header.degree, header.linear), (1, 1, 1));
        let [g] = field.records() else {
            panic!("one splat is left");
        };
        assert_eq!(g.position, SPLAT.position);
        assert_eq!(g.axes(), Quat::from_xyzw(0.0, 0.0, 1.0, 0.0));
        assert_eq!(g.scale, [0.5, 2.0 * THINNEST, 2.0]);
        assert_eq!(g.opacity(), 32768);
        let half = |x| u32::from(f16::from_f32(x).to_bits());
        assert_eq!(g.color[0], half(0.25) | half(1.5) << 16);
        // The largest is 1, so the shared exponent is 0 and the step 1 / 127.
        assert_eq!(
            bytemuck::cast_slice::<u32, u8>(field.harmonics()),
            [128, 64, 129, 0, 32, 0, 0, 0, 0, 127, 0, 0]
        );
        assert_eq!(
            SplatsHeader::parse(bytemuck::bytes_of(&header)).unwrap(),
            header
        );
        // sqrt(2 ln(32768 / 741)) standard deviations, and the margin.
        let reach = |a: usize| (header.bounds.max[a] - SPLAT.position[a]) / SPLAT.scale[a];
        assert!([0, 2].iter().all(|&a| (reach(a) - 2.7539).abs() < 1e-3));
    }

    #[test]
    fn pages_hold_every_splat_once() {
        let header = SplatsHeader {
            count: 2 * PAGE + 1,
            degree: 2,
            ..HEADER
        };
        let page = PAGE as usize;
        let pages: Vec<_> = (0..header.pages()).map(|p| header.page(p)).collect();
        assert_eq!(pages, [0..page, page..2 * page, 2 * page..2 * page + 1]);
        assert_eq!(
            header.records_blob(2) + 1,
            header.harmonics_blob(0).unwrap()
        );
        assert_eq!(HEADER.pages(), 0);
    }

    #[test]
    fn refuses_other_headers() {
        let degree = SplatsHeader {
            degree: 4,
            ..HEADER
        };
        let linear = SplatsHeader {
            linear: 2,
            ..HEADER
        };
        for h in [degree, linear] {
            assert!(SplatsHeader::parse(bytemuck::bytes_of(&h)).is_err());
        }
        assert!(SplatsHeader::parse(&[0; 8]).is_err());
    }
}
