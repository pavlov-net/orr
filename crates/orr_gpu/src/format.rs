/// A texel format. Names give the channels and their bits in memory order from the lowest byte;
/// packed formats name them from the texel's top bit down. Block-compressed (BC) formats store
/// $4 \times 4$ texel blocks.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Format {
    /// One 8-bit channel, unsigned normalized to `[0, 1]`.
    R8Unorm,
    /// One 8-bit channel, signed normalized to `[-1, 1]`.
    R8Snorm,
    /// One 8-bit unsigned integer channel.
    R8Uint,
    /// Two 8-bit channels, unsigned normalized.
    Rg8Unorm,
    /// Two 8-bit channels, signed normalized.
    Rg8Snorm,
    /// Four 8-bit channels, unsigned normalized.
    Rgba8Unorm,
    /// Four 8-bit channels, sRGB-encoded color and linear alpha; reads decode to linear.
    Rgba8Srgb,
    /// Four 8-bit channels, signed normalized.
    Rgba8Snorm,
    /// Four 8-bit unsigned integer channels.
    Rgba8Uint,
    /// Four 8-bit channels in blue, green, red, alpha byte order, unsigned normalized.
    Bgra8Unorm,
    /// Four 8-bit channels in blue, green, red, alpha byte order, sRGB-encoded color.
    Bgra8Srgb,
    /// 16-bit texels of four 4-bit channels: alpha in the top bits, then red, green, blue.
    A4r4g4b4Unorm,
    /// One 16-bit channel, unsigned normalized.
    R16Unorm,
    /// One 16-bit channel, signed normalized.
    R16Snorm,
    /// One 16-bit float channel.
    R16Float,
    /// One 16-bit unsigned integer channel.
    R16Uint,
    /// Two 16-bit channels, unsigned normalized.
    Rg16Unorm,
    /// Two 16-bit float channels.
    Rg16Float,
    /// Two 16-bit unsigned integer channels.
    Rg16Uint,
    /// Four 16-bit channels, unsigned normalized.
    Rgba16Unorm,
    /// Four 16-bit float channels.
    Rgba16Float,
    /// Four 16-bit unsigned integer channels.
    Rgba16Uint,
    /// One 32-bit float channel.
    R32Float,
    /// One 32-bit unsigned integer channel.
    R32Uint,
    /// One 32-bit signed integer channel.
    R32Sint,
    /// Two 32-bit float channels.
    Rg32Float,
    /// Two 32-bit unsigned integer channels.
    Rg32Uint,
    /// Four 32-bit float channels.
    Rgba32Float,
    /// Four 32-bit unsigned integer channels.
    Rgba32Uint,
    /// 64-bit integer texels for image atomics; shaders name it `RWTexture2D<uint64_t, 0, 40>`.
    R64Uint,
    /// 32-bit texels, unsigned normalized: 2-bit alpha in the top bits, then 10-bit blue, green,
    /// red.
    A2b10g10r10Unorm,
    /// 32-bit texels of unsigned floats: 10-bit blue in the top bits, then 11-bit green and red.
    B10g11r11Ufloat,
    /// 32-bit texels of a shared 5-bit exponent in the top bits, then 9-bit blue, green and red
    /// mantissas.
    E5b9g9r9Ufloat,
    /// 16-bit unsigned normalized depth.
    D16Unorm,
    /// 32-bit float depth.
    D32Float,
    /// 32-bit float depth with 8-bit unsigned integer stencil.
    D32FloatS8Uint,
    /// BC1 (DXT1) blocks: RGB with 1-bit alpha, unsigned normalized.
    Bc1Unorm,
    /// BC1 blocks with sRGB-encoded color.
    Bc1Srgb,
    /// BC3 (DXT5) blocks: RGB with interpolated alpha, unsigned normalized.
    Bc3Unorm,
    /// BC3 blocks with sRGB-encoded color.
    Bc3Srgb,
    /// BC4 blocks: one channel, unsigned normalized.
    Bc4Unorm,
    /// BC4 blocks: one channel, signed normalized.
    Bc4Snorm,
    /// BC5 blocks: two channels, unsigned normalized.
    Bc5Unorm,
    /// BC5 blocks: two channels, signed normalized.
    Bc5Snorm,
    /// BC6H blocks: RGB unsigned half floats.
    Bc6hUfloat,
    /// BC6H blocks: RGB signed half floats.
    Bc6hSfloat,
    /// BC7 blocks: RGBA, unsigned normalized.
    Bc7Unorm,
    /// BC7 blocks with sRGB-encoded color.
    Bc7Srgb,
}

impl Format {
    /// Bytes per texel, or per $4 \times 4$ block for block-compressed formats. Depth-stencil
    /// formats count the depth aspect, the one copies move.
    pub const fn block_bytes(self) -> u32 {
        use Format::*;
        match self {
            R8Unorm | R8Snorm | R8Uint => 1,
            Rg8Unorm | Rg8Snorm | A4r4g4b4Unorm | R16Unorm | R16Snorm | R16Float | R16Uint
            | D16Unorm => 2,
            Rgba8Unorm | Rgba8Srgb | Rgba8Snorm | Rgba8Uint | Bgra8Unorm | Bgra8Srgb
            | Rg16Unorm | Rg16Float | Rg16Uint | R32Float | R32Uint | R32Sint
            | A2b10g10r10Unorm | B10g11r11Ufloat | E5b9g9r9Ufloat | D32Float | D32FloatS8Uint => 4,
            Rgba16Unorm | Rgba16Float | Rgba16Uint | Rg32Float | Rg32Uint | R64Uint | Bc1Unorm
            | Bc1Srgb | Bc4Unorm | Bc4Snorm => 8,
            Rgba32Float | Rgba32Uint | Bc3Unorm | Bc3Srgb | Bc5Unorm | Bc5Snorm | Bc6hUfloat
            | Bc6hSfloat | Bc7Unorm | Bc7Srgb => 16,
        }
    }

    /// Texels per block side: 4 for block-compressed formats, 1 otherwise.
    pub const fn block_extent(self) -> u32 {
        if self.is_compressed() { 4 } else { 1 }
    }

    const fn is_compressed(self) -> bool {
        use Format::*;
        matches!(
            self,
            Bc1Unorm
                | Bc1Srgb
                | Bc3Unorm
                | Bc3Srgb
                | Bc4Unorm
                | Bc4Snorm
                | Bc5Unorm
                | Bc5Snorm
                | Bc6hUfloat
                | Bc6hSfloat
                | Bc7Unorm
                | Bc7Srgb
        )
    }

    pub(crate) const fn is_depth(self) -> bool {
        matches!(
            self,
            Format::D16Unorm | Format::D32Float | Format::D32FloatS8Uint
        )
    }

    pub(crate) const fn has_stencil(self) -> bool {
        matches!(self, Format::D32FloatS8Uint)
    }

    /// Bytes a tightly packed `width` x `height` x `depth` region takes.
    pub const fn region_bytes(self, extent: [u32; 3]) -> u64 {
        let b = self.block_extent();
        extent[0].div_ceil(b) as u64
            * extent[1].div_ceil(b) as u64
            * extent[2] as u64
            * self.block_bytes() as u64
    }
}
