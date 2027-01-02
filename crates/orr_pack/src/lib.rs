//! orr's cooked `.orr` archive format: the container ([`Archive`], [`ArchiveWriter`], [`Target`]),
//! asset identity ([`AssetId`], [`names`]), scene layouts ([`layout`]), the record types of each
//! asset class and the Slang modules kernels read them with.
//!
//! Applications using `orr` reach this crate as `orr::pack` (most often for [`AssetId::from_name`],
//! [`names`] and [`layout`]), and normally produce `.orr` files with `orr_cook`. Use `orr_pack`
//! directly when building custom asset tools, inspectors or user asset classes.
//!
//! # Reading and writing
//!
//! Open an archive from disk with [`Archive::open`] or from bytes with [`Archive::from_memory`].
//! Look up entries by [`AssetId`] with [`Archive::find`] or [`Archive::expect`], inspect their
//! [`Blob`]s with [`Archive::blobs`], and read/decompress payloads with [`Archive::read`] or
//! [`Archive::read_chunk`]. To author an archive, stream entries into [`ArchiveWriter`] targeting
//! a file or in-memory buffer ([`Target`]).
//!
//! # Container layout
//!
//! An archive starts with its [`Header`] in a 4 KiB page, then 4 KiB-aligned payload blobs, and
//! ends with one 4 KiB-aligned index range (a copy of the header, the table of contents and
//! the mount section), so a writer streams the payload and appends the index. An open file archive
//! holds the table of contents in memory and reads every blob from the file. Each asset is an
//! [`Entry`] with one or more [`Blob`]s; blobs are compressed per [`Chunk`] (via
//! [Zstandard](https://facebook.github.io/zstd/) or
//! [GDeflate](https://github.com/NVIDIA/libdeflate/tree/gdeflate), see [`Codec`]) so a chunk
//! reads and decodes alone. On Apple platforms an archive may also keep payload blobs in a Metal IO
//! file beside it ([`Codec::MetalIo`]), which Metal's IO command queues decompress as they load.
//!
//! # Asset classes and Slang modules
//!
//! Each class module documents its blobs and the records they hold: [`mesh`], [`cards`], [`subd`],
//! [`groom`], [`splats`], [`model`], [`material`], [`texture`], [`tiles`], [`neural`], [`raster`], [`volume`],
//! [`skeleton`], [`clip`], [`instance`], [`layout`], [`physics`], [`collision`] and [`sound`]. The Slang
//! modules under `orr_pack.*` (`mesh`, `page_codec`, `subd`, `groom`, `splats`, `volume`,
//! `skeleton`, `instance`, `neural` and `normal_map`) read the same layouts on the GPU.
//! [`sound`] also holds what sound takes a material to be made of.
//!
//! Enable the optional `serde` feature for `Deserialize` on [`sound::SoundMaterial`].

mod archive;
mod bc_split;
mod blob;
pub mod cards;
pub mod clip;
mod codec;
pub mod collision;
mod format;
mod gdeflate;
pub mod groom;
pub mod instance;
pub mod layout;
pub mod material;
pub mod mesh;
mod metal_io;
pub mod model;
pub mod names;
pub mod neural;
pub mod physics;
pub mod raster;
pub mod skeleton;
pub mod sound;
pub mod splats;
pub mod subd;
pub mod texture;
pub mod tiles;
pub mod volume;
mod writer;

// The formats are little-endian, and code using them casts plain data without swapping.
const _: () = assert!(cfg!(target_endian = "little"));

use std::fmt;
use std::path::PathBuf;

use bytemuck::{Pod, Zeroable};
use orr_math::Affine3;

pub use archive::{Archive, StoredRange};
pub use bc_split::BcLayout;
pub use format::{Blob, Chunk, Entry, Header, StrRef};
pub use metal_io::{METAL_IO_CHUNK, MetalIoDone, MetalIoLoad, MetalIoMethod, metal_io_path};
pub use writer::{ArchiveWriter, BlobIn, DEFAULT_CHUNK, EncodedBlob, EntryBlobs, Target};

/// Stable asset identity: the first 16 bytes of blake3 of the logical name.
#[repr(transparent)]
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
pub struct AssetId(pub [u8; 16]);

impl AssetId {
    /// No asset.
    pub const NONE: Self = Self([0; 16]);

    /// The id of the entry named `name`.
    pub fn from_name(name: &str) -> Self {
        let mut id = [0; 16];
        id.copy_from_slice(&blake3::hash(name.as_bytes()).as_bytes()[..16]);
        Self(id)
    }
}

impl fmt::Debug for AssetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for AssetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

/// A blake3 hash.
#[repr(transparent)]
#[derive(Copy, Clone, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct Hash32(pub [u8; 32]);

impl Hash32 {
    /// The hash of `bytes`.
    pub fn of(bytes: &[u8]) -> Self {
        Self(*blake3::hash(bytes).as_bytes())
    }

    fn finish(h: &blake3::Hasher) -> Self {
        Self(*h.finalize().as_bytes())
    }
}

impl fmt::Debug for Hash32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

/// An axis-aligned box.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct Aabb {
    /// The smallest corner.
    pub min: [f32; 3],
    /// The largest corner.
    pub max: [f32; 3],
}

impl Aabb {
    /// The box that contains nothing: min above max.
    pub const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    /// Grows the box to hold point `p`.
    #[inline]
    pub fn extend(&mut self, p: [f32; 3]) {
        self.min = [0, 1, 2].map(|a| self.min[a].min(p[a]));
        self.max = [0, 1, 2].map(|a| self.max[a].max(p[a]));
    }

    /// Grows the box to hold `o`, which adds nothing when it is [`Self::EMPTY`].
    #[inline]
    pub fn union(&mut self, o: &Self) {
        self.min = [0, 1, 2].map(|a| self.min[a].min(o.min[a]));
        self.max = [0, 1, 2].map(|a| self.max[a].max(o.max[a]));
    }
}

/// An affine transform as three rows `[R | t]`, 48 B: the layout GPU tables and cooked data
/// store and shaders read as `float3x4`. Compute with [`Affine3`] and convert with `From`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct AffineRows {
    /// Row `i` is `[R_i0, R_i1, R_i2, t_i]`: the rotation and scale row, then the translation.
    pub rows: [[f32; 4]; 3],
}

impl From<Affine3> for AffineRows {
    fn from(a: Affine3) -> Self {
        let [x, y, z, t] = a.to_cols_array_2d();
        Self {
            rows: [0, 1, 2].map(|i| [x[i], y[i], z[i], t[i]]),
        }
    }
}

impl From<AffineRows> for Affine3 {
    fn from(a: AffineRows) -> Self {
        Self::from_cols_array_2d(&[0, 1, 2, 3].map(|c| a.rows.map(|r| r[c])))
    }
}

/// A bounding sphere.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Sphere {
    /// The center.
    pub center: [f32; 3],
    /// The radius, in the units of the center.
    pub radius: f32,
}

/// A range of records in a table: `first..first + count`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Span {
    /// The first record.
    pub first: u32,
    /// The number of records.
    pub count: u32,
}

impl Span {
    /// The records' indices.
    pub fn range(self) -> std::ops::Range<usize> {
        let first = self.first as usize;
        first..first + self.count as usize
    }
}

/// Built-in asset classes. Values from [`Class::USER_FIRST`] up are consumer classes.
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Class {
    /// A meshlet mesh ([`mesh`]).
    Mesh = 1,
    /// A texture with its mips ([`texture`]).
    Texture = 2,
    /// A material ([`material`]).
    Material = 3,
    /// A model: a mesh with its material per section ([`model`]).
    Model = 4,
    /// A page of placed instances ([`instance`]).
    InstancePage = 5,
    /// Tiled LOD pyramids of one or more raster layers over a square of the world ([`raster`]).
    RasterSet = 6,
    /// A skeleton's joints and rest pose ([`skeleton`]).
    Skeleton = 7,
    /// An animation clip of a skeleton ([`clip`]).
    Clip = 8,
    /// A set of textures compressed together as a neural texture set ([`neural`]).
    NeuralTextureSet = 9,
    /// A subdivision cage ([`subd`]).
    Subd = 10,
    /// A sparse volume of scalar grids ([`volume`]).
    Volume = 11,
    /// The textures a material slot reads across uv space, one per unit square, as a UDIM set
    /// lays them out ([`tiles`]).
    TextureTiles = 12,
    /// What a cooked source holds besides its assets: its groups, partitions, lights, decals,
    /// cameras, environments and placed sounds ([`layout`]).
    Layout = 13,
    /// The micromaps and shading of baked cards that cards meshes share ([`cards`]).
    Cards = 14,
    /// The rigid bodies, colliders and joints of a cooked source or of one of its models
    /// ([`physics`]).
    Physics = 15,
    /// Triangles or convex hulls that shapes of physics entries collide with ([`collision`]).
    Collision = 16,
    /// Strands of hair, fur or other thin curves ([`groom`]).
    Groom = 17,
    /// A field of Gaussian splats ([`splats`]).
    Splats = 18,
    /// A recorded sound ([`sound`]).
    Sound = 19,
}

/// Current schema of each built-in class whose format this crate defines.
const SCHEMAS: &[(Class, u16)] = &[
    (Class::Mesh, mesh::SCHEMA),
    (Class::Material, material::SCHEMA),
    (Class::Model, model::SCHEMA),
    (Class::Texture, texture::SCHEMA),
    (Class::InstancePage, instance::SCHEMA),
    (Class::RasterSet, raster::SCHEMA),
    (Class::Skeleton, skeleton::SCHEMA),
    (Class::Clip, clip::SCHEMA),
    (Class::NeuralTextureSet, neural::SCHEMA),
    (Class::Subd, subd::SCHEMA),
    (Class::Volume, volume::SCHEMA),
    (Class::TextureTiles, tiles::SCHEMA),
    (Class::Layout, layout::SCHEMA),
    (Class::Cards, cards::SCHEMA),
    (Class::Physics, physics::SCHEMA),
    (Class::Collision, collision::SCHEMA),
    (Class::Groom, groom::SCHEMA),
    (Class::Splats, splats::SCHEMA),
    (Class::Sound, sound::SCHEMA),
];

impl Class {
    /// The first value of a consumer class. Values below it are reserved for built-in classes.
    pub const USER_FIRST: u16 = 0x8000;
    const ALL: [Self; 19] = [
        Self::Mesh,
        Self::Texture,
        Self::Material,
        Self::Model,
        Self::InstancePage,
        Self::RasterSet,
        Self::Skeleton,
        Self::Clip,
        Self::NeuralTextureSet,
        Self::Subd,
        Self::Volume,
        Self::TextureTiles,
        Self::Layout,
        Self::Cards,
        Self::Physics,
        Self::Collision,
        Self::Groom,
        Self::Splats,
        Self::Sound,
    ];

    /// The built-in class with value `v`, or `None` for an unknown or consumer class.
    pub fn from_u16(v: u16) -> Option<Self> {
        Self::ALL.into_iter().find(|c| *c as u16 == v)
    }

    /// The class's name in manifests and tools, such as `"instance-page"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Mesh => "mesh",
            Self::Texture => "texture",
            Self::Material => "material",
            Self::Model => "model",
            Self::InstancePage => "instance-page",
            Self::RasterSet => "raster-set",
            Self::Skeleton => "skeleton",
            Self::Clip => "clip",
            Self::NeuralTextureSet => "neural-texture-set",
            Self::Subd => "subd",
            Self::Volume => "volume",
            Self::TextureTiles => "texture-tiles",
            Self::Layout => "layout",
            Self::Cards => "cards",
            Self::Physics => "physics",
            Self::Collision => "collision",
            Self::Groom => "groom",
            Self::Splats => "splats",
            Self::Sound => "sound",
        }
    }

    /// The built-in class named `name` (see [`Self::name`]).
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.name() == name)
    }

    /// The schema this crate reads and writes for the class, if it defines the class's format.
    pub fn schema(self) -> Option<u16> {
        SCHEMAS.iter().find(|(c, _)| *c == self).map(|(_, s)| *s)
    }
}

impl From<Class> for u16 {
    fn from(c: Class) -> u16 {
        c as u16
    }
}

/// Blob compression.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Codec {
    /// Stored as written.
    None = 0,
    /// Zstandard, one frame per chunk.
    Zstd = 1,
    /// GDeflate 1.0 pages of at most 64 KiB, which the GPU decompresses where it can;
    /// [`Archive`] reads decode them on the CPU.
    GDeflate = 2,
    /// In the archive's Metal IO file ([`metal_io_path`]), which Metal's IO command queues
    /// read and decompress; [`Blob::offset`] is the blob's offset in its decoded bytes. Only
    /// Apple platforms write and read it.
    MetalIo = 3,
}

/// A GDeflate 1.0 encoder for [`ArchiveWriter`]. orr_pack decodes GDeflate itself but has no
/// encoder; orr_cook provides one.
pub trait GDeflate: Send + Sync {
    /// Appends the compressed form of `page`, at most [`GDEFLATE_PAGE`] bytes, to `out`.
    fn compress(&self, page: &[u8], out: &mut Vec<u8>) -> Result<()>;
}

/// Largest decoded GDeflate page and chunk: the decompression region limit.
pub const GDEFLATE_PAGE: u32 = 64 << 10;

/// A reversible byte transform applied to each chunk before compression and undone by
/// [`Archive::decode`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Filter {
    /// Bytes stay as they are.
    None,
    /// Splits each chunk into four planes of byte 0, 1, 2 and 3 of every 4-byte word; a
    /// trailing partial word stays in place.
    BytePlanes4,
    /// Splits the BCn blocks of each chunk into streams of like fields: endpoints, then
    /// indices. BC6H and BC7 blocks are grouped by mode after a stream of one mode byte per
    /// block, so the split is longer than the blocks. Bytes after the last whole block stay
    /// at the end.
    BcSplit(BcLayout),
    /// Splits each chunk into sixteen planes of byte 0 to 15 of every 16-byte block; bytes
    /// after the last whole block stay at the end. BC6H and BC7 take it in GDeflate blobs, whose
    /// filters the GPU undoes (see [`Filter::gpu_fields`]).
    BytePlanes16,
}

impl Filter {
    /// The filter GDeflate blobs store in place of `self`: the byte planes of BC6H and BC7
    /// blocks, none for BC4 (its split leaves GDeflate's match finder less than the plain
    /// blocks) and for filters the GPU can't undo, else `self`.
    pub(crate) fn for_gdeflate(self) -> Self {
        match self {
            Self::BcSplit(BcLayout::Bc6h | BcLayout::Bc7) => Self::BytePlanes16,
            Self::BcSplit(BcLayout::Bc4) => Self::None,
            f if f.gpu_undoes() => f,
            _ => Self::None,
        }
    }

    /// Whether the GPU undoes the filter: none, or one [`Filter::gpu_fields`] describes.
    pub(crate) fn gpu_undoes(self) -> bool {
        self == Self::None || self.gpu_fields().is_some()
    }

    /// How the GPU undoes the filter, as a byte permutation of each chunk's whole blocks, for
    /// every filter but none and the mode-grouped splits of BC6H and BC7. The filtered chunk
    /// holds fields one after another, each a run of bytes of every block in order, and the
    /// bytes after the last whole block at the end. Returns log2 of the block bytes, at least 4
    /// bytes, and for each byte of a block: the bytes per block of the fields before its field
    /// (bits 0 to 7), its field's bytes per block (bits 8 to 15) and its offset in the field
    /// (bits 16 to 23). Byte `p` of block `k` of a chunk of `n` whole blocks is then at
    /// `before * n + k * len + offset`.
    pub fn gpu_fields(self) -> Option<(u32, [u32; 16])> {
        let (block, fields) = match self {
            Self::BytePlanes4 => (4, &bc_split::PLANES4),
            Self::BytePlanes16 => (16, &bc_split::PLANES16),
            Self::BcSplit(l) => l.fields()?,
            Self::None => return None,
        };
        let mut table = [0; 16];
        let mut before = 0;
        for &(offset, len) in fields.iter().flatten() {
            for i in 0..len {
                table[offset + i] = (before | len << 8 | i << 16) as u32;
            }
            before += len;
        }
        Some((block.trailing_zeros(), table))
    }
}

/// Why reading or writing an archive failed.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The file could not be read or written.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// The file does not start with an archive header.
    #[error("not an orr archive")]
    NotArchive,
    /// The archive is in a format version this crate does not read.
    #[error("archive format version {found}, this reader reads {expected}")]
    Version {
        /// The archive's version.
        found: u32,
        /// The version this crate reads and writes.
        expected: u32,
    },
    /// The file ends before a range the header or a blob says it holds.
    #[error("archive truncated: {have} of {need} bytes")]
    Truncated {
        /// The length in bytes the read needs.
        need: u64,
        /// The length in bytes there was.
        have: u64,
    },
    /// The table of contents does not hash to the header's hash or does not fit its layout.
    #[error("archive table of contents is corrupt")]
    CorruptToc,
    /// The archive or an entry breaks a rule of the format; the text says which.
    #[error("archive is malformed: {0}")]
    Malformed(&'static str),
    /// No entry has this id.
    #[error("asset {0} is not in the archive")]
    Missing(AssetId),
    /// The entry is of another class than the reader asked for.
    #[error("{name}: class {found}, expected {expected}")]
    Class {
        /// The entry's name.
        name: String,
        /// The entry's class.
        found: u16,
        /// The class the reader asked for.
        expected: u16,
    },
    /// The entry is at another schema of its class than the reader reads, so it needs cooking
    /// again.
    #[error("{name}: schema {found}, expected {expected}")]
    Schema {
        /// The entry's name.
        name: String,
        /// The entry's schema.
        found: u16,
        /// The schema the reader reads.
        expected: u16,
    },
    /// [`Archive::verify`] decoded an entry's blobs and they hash to another value than the
    /// entry's [`Entry::content_hash`].
    #[error("{name}: content hash does not match the decoded bytes")]
    ContentHash {
        /// The entry's name.
        name: String,
    },
    /// A blob's stored bytes do not decode to its raw length.
    #[error("blob does not decode: {0}")]
    Decode(String),
    /// A value cannot be encoded in the format; the text says which.
    #[error("blob does not encode: {0}")]
    Encode(String),
    /// A source or destination buffer is shorter than, or not, the length the call needs.
    #[error("buffer holds {have} bytes, needs {need}")]
    BufferSize {
        /// The length in bytes the read fills.
        need: usize,
        /// The buffer's length in bytes.
        have: usize,
    },
    /// [`ArchiveWriter`] was given a second entry with this name, or a name whose
    /// [`AssetId`] is [`AssetId::NONE`].
    #[error("asset {0} was already added")]
    Duplicate(String),
    /// A blob or chunk request is out of range, or the writer cannot store a blob as asked
    /// (such as a [`Codec::GDeflate`] blob without a [`GDeflate`] encoder or in the mount section).
    #[error("invalid blob: {0}")]
    InvalidBlob(&'static str),
    /// The archive holds [`Codec::MetalIo`] blobs, which only Apple platforms read and write, or
    /// Metal could not read or write its Metal IO file; the text says which.
    #[error("Metal IO: {0}")]
    MetalIo(String),
    /// The finished archive could not be moved over the file at `path`. It waits next to it at
    /// `<path>.tmp`.
    #[error("cannot replace {path}: {source}")]
    Replace {
        /// The archive's path.
        path: PathBuf,
        /// Why the rename failed.
        source: std::io::Error,
    },
}

/// A result whose error defaults to [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;
