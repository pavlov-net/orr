//! Reads the weights Open Image Denoise trains: a `.tza` archive of named tensors.

use std::collections::HashMap;

use half::f16;

use crate::shaders::{block_dot, frame};
use crate::{Error, Result};

/// The trained weights of `RTViewportTemporalDenoiseUpscale`, quantized to 8 bits, from Open Image
/// Denoise 3 or pruned from it. The network's shape comes from them, so a model with fewer channels
/// or with weights cut to 0 runs faster.
#[derive(Clone, Debug)]
pub struct Model {
    /// How much of the history a pixel can take on.
    pub(crate) accumulation: f32,
    /// The relative difference in depth from which the history shows another surface.
    pub(crate) disocclusion: f32,
    pub(crate) embed: [Embedding; 2],
    pub(crate) blocks: Vec<Block>,
}

/// A 1x1 convolution in floating point.
#[derive(Clone, Debug)]
pub(crate) struct Embedding {
    pub(crate) inputs: usize,
    pub(crate) outputs: usize,
    /// By output, then input channel.
    pub(crate) weights: Vec<f32>,
    pub(crate) bias: Vec<f32>,
}

/// A convolution with 8-bit weights.
#[derive(Clone, Debug)]
pub(crate) struct Convolution {
    pub(crate) inputs: usize,
    pub(crate) outputs: usize,
    /// 1 or 3.
    pub(crate) size: usize,
    /// By output channel, input channel, row and column.
    pub(crate) weights: Vec<i8>,
    pub(crate) scale: Vec<f32>,
    pub(crate) bias: Vec<f32>,
}

/// The convolutions one dispatch runs.
#[derive(Clone, Debug)]
pub(crate) struct Block {
    pub(crate) spatial: Convolution,
    pub(crate) expand: Option<Convolution>,
    pub(crate) project: Option<Convolution>,
    pub(crate) features: Option<Convolution>,
    /// The spatial convolution's codes times this are added to the projection's.
    pub(crate) residual: f32,
}

/// Where a block is in the network.
pub(crate) struct Place {
    pub(crate) name: &'static str,
    /// Halvings from the output's resolution to the block's.
    pub(crate) level: u32,
    /// The block's codes are pooled to half its resolution.
    pub(crate) pools: bool,
    /// The block whose codes it adds to those of the one before it, brought up to its resolution;
    /// `Some(None)` for the embedding.
    pub(crate) skip: Option<Option<usize>>,
    /// The filter level its features are for, and how many each of its pixels has.
    pub(crate) features: Option<(usize, usize)>,
}

const fn place(name: &'static str, level: u32) -> Place {
    Place {
        name,
        level,
        pools: false,
        skip: None,
        features: None,
    }
}

/// The network's blocks in the order they run.
pub(crate) const PLACES: [Place; 10] = [
    Place {
        pools: true,
        ..place("enc0", 1)
    },
    Place {
        pools: true,
        ..place("enc1", 2)
    },
    Place {
        pools: true,
        ..place("enc2", 3)
    },
    Place {
        pools: true,
        ..place("enc3", 4)
    },
    place("enc4a", 5),
    Place {
        features: Some((4, 9)),
        ..place("enc4b", 5)
    },
    Place {
        skip: Some(Some(2)),
        features: Some((3, 14)),
        ..place("dec3", 4)
    },
    Place {
        skip: Some(Some(1)),
        features: Some((2, 14)),
        ..place("dec2", 3)
    },
    Place {
        skip: Some(Some(0)),
        features: Some((1, 14)),
        ..place("dec1", 2)
    },
    Place {
        skip: Some(None),
        features: Some((0, 30)),
        ..place("dec0", 1)
    },
];

/// What the network reads for each output pixel.
pub(crate) const INPUT_CHANNELS: usize = 26;
/// What the embedding gives each output pixel; four pixels make one of the first block's.
pub(crate) const EMBEDDED_CHANNELS: usize = 4 * frame::EMBED_OUTPUTS as usize;
/// The pixels a workgroup of `block_dot.slang` takes.
pub(crate) const DOT_TILE: [usize; 2] = [block_dot::WIDTH as usize, block_dot::HEIGHT as usize];
/// Words of shared memory every Vulkan device has.
const SHARED_WORDS: usize = 4096;

impl Model {
    /// Reads a `.tza` file's bytes.
    pub fn new(tza: &[u8]) -> Result<Self> {
        let archive = Archive::new(tza)?;
        let embed = [
            archive.embedding("embed.conv_a")?,
            archive.embedding("embed.conv_b")?,
        ];
        let [first, second] = &embed;
        if first.inputs != INPUT_CHANNELS
            || second.inputs != first.outputs
            || second.outputs != EMBEDDED_CHANNELS
            || !first.outputs.is_multiple_of(4)
            || first.outputs > 4 * frame::EMBED_MIDDLE as usize
        {
            return Err(Error::Shape("embed".into()));
        }
        let mut blocks: Vec<Block> = Vec::with_capacity(PLACES.len());
        for place in &PLACES {
            let block = archive.block(place)?;
            let before = blocks.last().map_or(4 * EMBEDDED_CHANNELS, Block::outputs);
            let skipped = place
                .skip
                .map(|s| s.map_or(4 * EMBEDDED_CHANNELS, |i| blocks[i].outputs()));
            if block.spatial.inputs != before || skipped.is_some_and(|s| s != before) {
                return Err(Error::Shape(place.name.into()));
            }
            blocks.push(block);
        }
        Ok(Self {
            accumulation: archive.scalar("accum_scale")?,
            disocclusion: archive.scalar("disocclusion_threshold")?,
            embed,
            blocks,
        })
    }
}

impl Block {
    /// Channels of the codes it passes on.
    pub(crate) fn outputs(&self) -> usize {
        self.project.as_ref().unwrap_or(&self.spatial).outputs
    }
}

/// A tensor's shape and its bytes.
struct Tensor<'a> {
    shape: Vec<usize>,
    kind: u8,
    bytes: &'a [u8],
}

struct Archive<'a>(HashMap<&'a str, Tensor<'a>>);

/// Reads little-endian fields one after another.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n).ok_or(Error::Truncated)?;
        self.0 = tail;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.bytes(N)?.try_into().expect("N bytes"))
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<usize> {
        usize::try_from(u64::from_le_bytes(self.array()?)).map_err(|_| Error::Truncated)
    }
}

impl<'a> Archive<'a> {
    fn new(tza: &'a [u8]) -> Result<Self> {
        let mut header = Reader(tza);
        let (magic, major) = (header.u16()?, header.u8()?);
        if magic != 0x41D7 || major != 3 {
            return Err(Error::Format);
        }
        let _minor = header.u8()?;
        let mut table = Reader(tza.get(header.u64()?..).ok_or(Error::Truncated)?);
        let mut tensors = HashMap::new();
        for _ in 0..table.u32()? {
            let length = table.u16()?;
            let name = str::from_utf8(table.bytes(length.into())?).map_err(|_| Error::Format)?;
            let dimensions = table.u8()?;
            let shape = (0..dimensions)
                .map(|_| Ok(table.u32()? as usize))
                .collect::<Result<Vec<_>>>()?;
            let _layout = table.bytes(dimensions.into())?;
            let (kind, compression) = (table.u8()?, table.u8()?);
            if compression != 0 {
                return Err(Error::Format);
            }
            let (offset, _packed) = (table.u64()?, table.u64()?);
            let width = match kind {
                b'f' => 4,
                b'h' => 2,
                b'b' | b'B' => 1,
                _ => return Err(Error::Format),
            };
            let bytes = shape
                .iter()
                .try_fold(width, |n: usize, d| n.checked_mul(*d))
                .and_then(|n| tza.get(offset..)?.get(..n))
                .ok_or(Error::Truncated)?;
            tensors.insert(name, Tensor { shape, kind, bytes });
        }
        Ok(Self(tensors))
    }

    fn get(&self, name: &str) -> Result<&Tensor<'a>> {
        self.0.get(name).ok_or_else(|| Error::Missing(name.into()))
    }

    /// The floats of the tensor `name`.
    fn floats(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.get(name)?;
        let wide = |b: &[u8; 4]| f32::from_le_bytes(*b);
        let half = |b: &[u8; 2]| f16::from_le_bytes(*b).to_f32();
        match t.kind {
            b'f' => Ok(t.bytes.as_chunks().0.iter().map(wide).collect()),
            b'h' => Ok(t.bytes.as_chunks().0.iter().map(half).collect()),
            _ => Err(Error::Shape(name.into())),
        }
    }

    fn scalar(&self, name: &str) -> Result<f32> {
        match self.floats(name)?[..] {
            [v] => Ok(v),
            _ => Err(Error::Shape(name.into())),
        }
    }

    /// Output channels, input channels and kernel size of the convolution `name`.
    fn shape(&self, name: &str) -> Result<[usize; 3]> {
        let weight = format!("{name}.weight");
        match self.get(&weight)?.shape[..] {
            [o, i, h, w] if h == w => Ok([o, i, h]),
            _ => Err(Error::Shape(weight)),
        }
    }

    /// One float to each of `outputs` channels.
    fn per_output(&self, name: &str, outputs: usize) -> Result<Vec<f32>> {
        let v = self.floats(name)?;
        if v.len() == outputs {
            Ok(v)
        } else {
            Err(Error::Shape(name.into()))
        }
    }

    fn embedding(&self, name: &str) -> Result<Embedding> {
        let [outputs, inputs, size] = self.shape(name)?;
        if size != 1 {
            return Err(Error::Shape(name.into()));
        }
        Ok(Embedding {
            inputs,
            outputs,
            weights: self.floats(&format!("{name}.weight"))?,
            bias: self.per_output(&format!("{name}.bias"), outputs)?,
        })
    }

    /// The convolution `name` of a kernel `size` wide.
    fn convolution(&self, name: &str, size: usize) -> Result<Convolution> {
        let [outputs, inputs, width] = self.shape(name)?;
        let weights = self.get(&format!("{name}.weight"))?;
        if width != size || weights.kind != b'b' {
            return Err(Error::Shape(name.into()));
        }
        Ok(Convolution {
            inputs,
            outputs,
            size,
            weights: weights.bytes.iter().map(|b| b.cast_signed()).collect(),
            scale: self.per_output(&format!("{name}.scale"), outputs)?,
            bias: self.per_output(&format!("{name}.bias"), outputs)?,
        })
    }

    fn block(&self, place: &Place) -> Result<Block> {
        let name = place.name;
        let has = |part: &str| {
            self.0
                .contains_key(format!("{name}.{part}.weight").as_str())
        };
        let optional = |part: &str| {
            has(part)
                .then(|| self.convolution(&format!("{name}.{part}"), 1))
                .transpose()
        };
        let spatial = self.convolution(&format!("{name}.spat_conv"), 3)?;
        let expand = optional("expd_conv")?;
        let project = optional("proj_conv")?;
        let features = optional("fe_conv")?;
        // The kernel adds a skip connection's codes as they are.
        if place.skip.is_some() {
            let add = name.replace("dec", "dec_add");
            for scale in ["up_scale", "skip_scale"] {
                if self.scalar(&format!("{add}.{scale}"))? != 1.0 {
                    return Err(Error::Shape(add));
                }
            }
        }
        let residual = match project {
            Some(_) => self.scalar(&format!("{name}.proj_conv.residual_scale"))?,
            None => 0.0,
        };
        let block = Block {
            spatial,
            expand,
            project,
            features,
            residual,
        };
        if block.fits(place) {
            Ok(block)
        } else {
            Err(Error::Shape(name.into()))
        }
    }
}

impl Block {
    /// Whether its layers follow from each other and are what its kernel can run.
    fn fits(&self, place: &Place) -> bool {
        let s = &self.spatial;
        let hidden = |c: &Convolution| c.outputs.is_multiple_of(32) && c.outputs > 0;
        // The last block passes on no codes, and only a block that ends in its expansion stores none.
        let passes_codes = !matches!(place.features, Some((0, _)));
        let last = match (&self.expand, &self.project) {
            (None, None) if passes_codes => s,
            (Some(e), None) if !passes_codes => e,
            (Some(e), Some(p))
                if passes_codes && p.inputs == e.outputs && p.outputs == s.outputs =>
            {
                p
            }
            _ => return false,
        };
        let expanded = self
            .expand
            .as_ref()
            .is_none_or(|e| e.inputs == s.outputs && hidden(e));
        let features = match (&self.features, place.features) {
            (None, None) => true,
            (Some(f), Some((_, n))) => f.inputs == last.outputs && f.outputs == 4 * n,
            _ => false,
        };
        s.inputs.is_multiple_of(32)
            && hidden(s)
            && expanded
            && features
            && self.shared_words(DOT_TILE) <= SHARED_WORDS
    }

    /// Words of shared memory a tile of this many pixels takes: its source with a pixel around it,
    /// or the expansion, then its codes or features (`tile.h`).
    pub(crate) fn shared_words(&self, [width, height]: [usize; 2]) -> usize {
        let words =
            |c: &Option<Convolution>| c.as_ref().map_or(0, |c| c.outputs.next_multiple_of(32) / 4);
        let pixels = width * height;
        let source = (width + 2) * (height + 2) * self.spatial.inputs / 4;
        let (spatial, features) = (self.spatial.outputs / 4, words(&self.features));
        let (wide, narrow) = if self.expand.is_some() && self.project.is_none() {
            (words(&self.expand), spatial.max(features))
        } else {
            (words(&self.expand).max(features), spatial)
        };
        source.max(pixels * wide) + pixels * narrow
    }
}
