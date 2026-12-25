//! Mip chains to stored texels: BCn through ctt with named encoders, uncompressed formats
//! directly.

use std::borrow::Cow;

use ctt::encoders::Encoder;
use ctt::encoders::bc7enc::Bc7encSettings;
use ctt::{
    AlphaMode, ColorSpace, ConvertSettings, Format, FormatDesc, FormatExt, ImageRef, Quality,
    SurfaceRef, TargetFormat, TextureKind,
};
use half::f16;
use orr_color::srgb8_encode;
use orr_pack::texture::{FormatInfo, vk};

use super::mips::settled;
use super::{DataFormat, Img, MipFilter, Usage};
use crate::simd;

mod float16;
mod snorm;
mod unorm;

/// Stored format of a cooked texture.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Encoding {
    /// RGB as sRGB, alpha linear.
    Bc7Srgb,
    Bc7,
    Bc5,
    /// Tangent-space normal maps store x and y as `orr_pack::texture::normal` says.
    Bc5Snorm,
    Bc4,
    Bc4Snorm,
    Bc6h,
    Raw(DataFormat),
}

impl Encoding {
    /// The format of `usage` from a source of signed normalized values or of floats.
    pub(super) fn of(usage: Usage, signed: bool, float: bool) -> Self {
        match usage {
            Usage::Color | Usage::ColorAlpha => Self::Bc7Srgb,
            Usage::Normal => Self::Bc5Snorm,
            Usage::Linear2 if signed => Self::Bc5Snorm,
            Usage::Linear2 => Self::Bc5,
            Usage::Linear1 if signed => Self::Bc4Snorm,
            Usage::Linear1 => Self::Bc4,
            Usage::Linear4 => Self::Bc7,
            Usage::Hdr | Usage::Environment { .. } => Self::Bc6h,
            // Half floats step 32 times coarser than R16 near 1.
            Usage::Displacement if float => Self::Raw(DataFormat::R32f),
            Usage::Displacement if signed => Self::Raw(DataFormat::R16Snorm),
            Usage::Displacement => Self::Raw(DataFormat::R16),
            Usage::Data(f) => Self::Raw(f),
        }
    }

    /// The range of values this stores; for formats of floats, the finite ones a filter can sum.
    pub(super) fn range(self) -> (f32, f32) {
        use DataFormat as D;
        let half = f16::MAX.to_f32();
        match self {
            Self::Bc4Snorm | Self::Bc5Snorm | Self::Raw(D::R16Snorm) => (-1.0, 1.0),
            Self::Bc6h => (0.0, half),
            Self::Raw(D::R16f | D::Rg16f | D::Rgba16f) => (-half, half),
            Self::Raw(D::R32f | D::Rg32f | D::Rgba32f) => (f32::MIN / 16.0, f32::MAX / 16.0),
            _ => (0.0, 1.0),
        }
    }

    /// The filter that makes this format's mips from `asked`. Kaiser's negative lobes are clipped
    /// at 0 in non-negative images, which adds energy, and around an HDR texel that is more than
    /// the mean of the image: one texel of 65504 in a white $64 \times 64$ more than doubles the
    /// $1 \times 1$.
    pub(super) fn mip_filter(self, asked: MipFilter) -> MipFilter {
        if self == Self::Bc6h {
            MipFilter::Box
        } else {
            asked
        }
    }

    pub(crate) fn vk_format(self) -> u32 {
        use vk::*;
        match self {
            Self::Bc7Srgb => BC7_SRGB,
            Self::Bc7 => BC7_UNORM,
            Self::Bc5 => BC5_UNORM,
            Self::Bc5Snorm => BC5_SNORM,
            Self::Bc4 => BC4_UNORM,
            Self::Bc4Snorm => BC4_SNORM,
            Self::Bc6h => BC6H_UFLOAT,
            Self::Raw(f) => match f {
                DataFormat::R8 => R8_UNORM,
                DataFormat::Rg8 => R8G8_UNORM,
                DataFormat::Rgba8 => R8G8B8A8_UNORM,
                DataFormat::Rgba8Srgb => R8G8B8A8_SRGB,
                DataFormat::R16 => R16_UNORM,
                DataFormat::R16Snorm => R16_SNORM,
                DataFormat::Rg16 => R16G16_UNORM,
                DataFormat::Rgba16 => R16G16B16A16_UNORM,
                DataFormat::R16f => R16_SFLOAT,
                DataFormat::Rg16f => R16G16_SFLOAT,
                DataFormat::Rgba16f => R16G16B16A16_SFLOAT,
                DataFormat::R32f => R32_SFLOAT,
                DataFormat::Rg32f => R32G32_SFLOAT,
                DataFormat::Rgba32f => R32G32B32A32_SFLOAT,
            },
        }
    }
}

/// Encodes `chains[layer][mip]`; returns tight block rows in the same shape.
pub(crate) fn encode(
    e: Encoding,
    q: Quality,
    chains: &[Vec<Img>],
) -> Result<Vec<Vec<Vec<u8>>>, String> {
    let _z = crate::profile::zone!("texture.encode");
    let f = FormatInfo::of(e.vk_format()).expect("known format");
    let mut out = match e {
        Encoding::Raw(d) => chains
            .iter()
            .map(|c| c.iter().map(|m| raw(d, m)).collect())
            .collect(),
        _ => bc(e, q, chains)?,
    };
    for (c, layer) in chains.iter().zip(&mut out) {
        for (m, bytes) in c.iter().zip(layer) {
            if bytes.len() != f.mip_bytes(m.w, m.h) {
                return Err(format!(
                    "encoder gave {} bytes for a {}x{} mip of {e:?}",
                    bytes.len(),
                    m.w,
                    m.h
                ));
            }
            match e {
                Encoding::Bc4Snorm => snorm::refit::<1>(m, bytes),
                Encoding::Bc5Snorm => snorm::refit::<2>(m, bytes),
                _ => {}
            }
        }
    }
    Ok(out)
}

/// `v.round()` as an integer, in operations that vectorize at every level; NaN gives 0.
fn rounded(v: f32) -> i32 {
    let whole = v as i32;
    let part = v - whole as f32;
    whole + i32::from(part >= 0.5) - i32::from(part <= -0.5)
}

fn unorm8(v: f32) -> u8 {
    rounded(v.clamp(0.0, 1.0) * 255.0) as u8
}

fn snorm8(v: f32) -> u8 {
    (rounded(v.clamp(-1.0, 1.0) * 127.0) as i8).cast_unsigned()
}

fn snorm16(v: f32) -> [u8; 2] {
    (rounded(v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()
}

/// `f` of every texel of `m`, one after another.
fn texel_bytes<const N: usize>(m: &Img, f: impl Fn(&[f32; 4]) -> [u8; N] + Sync) -> Vec<u8>
where
    [u8; N]: Default,
{
    simd::mapped(&m.px, f).into_flattened()
}

fn raw(d: DataFormat, m: &Img) -> Vec<u8> {
    use DataFormat as D;
    let le = |v: f32| v.to_le_bytes();
    match d {
        D::R8 => unorm::encode::<1, 1>(m),
        D::Rg8 => unorm::encode::<2, 1>(m),
        D::Rgba8 => unorm::encode::<4, 1>(m),
        D::Rgba8Srgb => texel_bytes(m, |p| {
            let [r, g, b] = [p[0], p[1], p[2]].map(srgb8_encode);
            [r, g, b, unorm8(p[3])]
        }),
        D::R16 => unorm::encode::<1, 2>(m),
        D::R16Snorm => texel_bytes(m, |p| snorm16(p[0])),
        D::Rg16 => unorm::encode::<2, 2>(m),
        D::Rgba16 => unorm::encode::<4, 2>(m),
        D::R16f => float16::encode::<1>(m),
        D::Rg16f => float16::encode::<2>(m),
        D::Rgba16f => float16::encode::<4>(m),
        D::R32f => texel_bytes(m, |p| le(p[0])),
        D::Rg32f => texel_bytes::<8>(m, |p| bytemuck::cast([le(p[0]), le(p[1])])),
        D::Rgba32f => texel_bytes::<16>(m, |p| bytemuck::cast(p.map(le))),
    }
}

fn bc_input(e: Encoding, width: u32) -> Format {
    use Encoding as E;
    use Format as F;
    match e {
        // The exact sRGB quantizer supplies the codes before ctt's approximate transfer.
        E::Bc7Srgb => F::R8G8B8A8_SRGB,
        E::Bc6h => F::R32G32B32A32_SFLOAT,
        E::Raw(_) => unreachable!("raw formats skip ctt"),
        // ctt describes every row of the chain with a u32 byte stride.
        _ if width <= u32::MAX / size_of::<[f32; 4]>() as u32 => F::R32G32B32A32_SFLOAT,
        E::Bc4 => F::R8_UNORM,
        E::Bc5 => F::R8G8_UNORM,
        E::Bc4Snorm => F::R8_SNORM,
        E::Bc5Snorm => F::R8G8_SNORM,
        E::Bc7 => F::R8G8B8A8_UNORM,
    }
}

fn bc(e: Encoding, quality: Quality, chains: &[Vec<Img>]) -> Result<Vec<Vec<Vec<u8>>>, String> {
    let width = chains
        .iter()
        .flatten()
        .map(|m| m.w)
        .max()
        .unwrap_or_default();
    let input = bc_input(e, width);
    let bpp = input.bytes_per_pixel().expect("uncompressed BC input") as u32;
    width
        .checked_mul(bpp)
        .ok_or("BC input row exceeds ctt's byte stride")?;
    let (lo, hi) = e.range();
    let inputs: Vec<Vec<Cow<'_, [u8]>>> = chains
        .iter()
        .map(|c| {
            c.iter()
                .map(|m| match input {
                    Format::R32G32B32A32_SFLOAT if e == Encoding::Bc6h => {
                        Cow::Owned(texel_bytes::<16>(m, |p| {
                            let [r, g, b] = [p[0], p[1], p[2]].map(|v| settled(v, lo, hi));
                            bytemuck::cast([r, g, b, 1.0].map(f32::to_le_bytes))
                        }))
                    }
                    Format::R32G32B32A32_SFLOAT => Cow::Borrowed(bytemuck::cast_slice(&m.px)),
                    Format::R8_UNORM => Cow::Owned(raw(DataFormat::R8, m)),
                    Format::R8G8_UNORM => Cow::Owned(raw(DataFormat::Rg8, m)),
                    Format::R8G8B8A8_UNORM => Cow::Owned(raw(DataFormat::Rgba8, m)),
                    Format::R8G8B8A8_SRGB => Cow::Owned(raw(DataFormat::Rgba8Srgb, m)),
                    Format::R8_SNORM => Cow::Owned(texel_bytes(m, |p| [snorm8(p[0])])),
                    Format::R8G8_SNORM => {
                        Cow::Owned(texel_bytes(m, |p| [snorm8(p[0]), snorm8(p[1])]))
                    }
                    _ => unreachable!("bc_input chooses a known format"),
                })
                .collect()
        })
        .collect();
    let image = ImageRef {
        surfaces: chains
            .iter()
            .zip(&inputs)
            .map(|(c, layer)| {
                c.iter()
                    .zip(layer)
                    .map(|(m, data)| SurfaceRef {
                        data,
                        width: m.w,
                        height: m.h,
                        depth: 1,
                        stride: m.w * bpp,
                        slice_stride: 0,
                    })
                    .collect()
            })
            .collect(),
        kind: TextureKind::Texture2D,
        desc: FormatDesc {
            format: input,
            color_space: if e == Encoding::Bc7Srgb {
                ColorSpace::Srgb
            } else {
                ColorSpace::Linear
            },
            // Straight would premultiply and divide back, losing color where alpha is 0.
            alpha: AlphaMode::Opaque,
        },
    };
    let amd = || Encoder::Amd(Default::default());
    let (target, encoder) = match e {
        Encoding::Bc7Srgb => (
            Format::BC7_SRGB_BLOCK,
            Encoder::Bc7enc(Bc7encSettings::default()),
        ),
        Encoding::Bc7 => (
            Format::BC7_UNORM_BLOCK,
            Encoder::Bc7enc(Bc7encSettings {
                perceptual: false,
                ..Bc7encSettings::default()
            }),
        ),
        Encoding::Bc5 => (Format::BC5_UNORM_BLOCK, amd()),
        Encoding::Bc5Snorm => (Format::BC5_SNORM_BLOCK, amd()),
        Encoding::Bc4 => (Format::BC4_UNORM_BLOCK, amd()),
        Encoding::Bc4Snorm => (Format::BC4_SNORM_BLOCK, amd()),
        Encoding::Bc6h => (
            Format::BC6H_UFLOAT_BLOCK,
            Encoder::Intel(Default::default()),
        ),
        Encoding::Raw(_) => unreachable!("raw formats skip ctt"),
    };
    let img = ctt::convert(
        image,
        ConvertSettings {
            format: Some(TargetFormat::Compressed {
                format: target,
                encoder,
            }),
            quality,
            mipmap: false,
            ..Default::default()
        },
    )
    .map_err(|err| format!("ctt: {err}"))?;
    Ok(img
        .surfaces
        .into_iter()
        .map(|layer| layer.into_iter().map(|s| s.data).collect())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_rounds_halves_away_from_zero() {
        for half in -65536..=65536 {
            let v = half as f32 / 2.0;
            for v in [v.next_down(), v, v.next_up()] {
                assert_eq!(rounded(v), v.round() as i32, "{v}");
            }
        }
        assert_eq!(rounded(f32::NAN), 0);
    }
}
